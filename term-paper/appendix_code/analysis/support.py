from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from . import config

class FuncRunInfo:
    def __init__(self, subject, experiment, run_path, anat_path, expanded_func_path, stim_on_path, stim_off_path):
        self.subject = subject
        self.experiment = experiment
        self.run_path = run_path
        self.anat_path = anat_path
        self.expanded_func_path = expanded_func_path
        self.stim_on_path = stim_on_path
        self.stim_off_path = stim_off_path

def find_auditory_runs():
    # walk experiment/subject/anat tree, find all the nii
    root = config.AUDITORY_ROOT
    if not root.exists(): return []
    runs = []
    for experiment_dir in (d for d in root.iterdir() if d.is_dir()):
        experiment = experiment_dir.name
        for subj_dir in (d for d in experiment_dir.iterdir() if d.is_dir()):
            subject, func_dir = subj_dir.name, subj_dir / "func"
            if not func_dir.exists(): continue
            anat_path = _pick_first_nii(subj_dir / "anat")
            expanded_func_path = _pick_first_nii(subj_dir / "Expanded_func")
            stim_on, stim_off = func_dir / "Stim_on.txt", func_dir / "Stim_off.txt"
            stim_on, stim_off = (stim_on if stim_on.exists() else None), (stim_off if stim_off.exists() else None)
            for nii in sorted(func_dir.glob("*.nii*")):
                runs.append(FuncRunInfo(subject, experiment, nii, anat_path, expanded_func_path, stim_on, stim_off))
    return runs

def _pick_first_nii(directory): # use first found.
    if not directory.exists(): return None
    for ext in ("*.nii.gz", "*.nii"):
        files = sorted(directory.glob(ext))
        if files: return files[0]
    return None

def load_img(path):
    return nib.load(str(path))  # avoid weird pathing behavior

def save_img(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))

def build_events_from_stim_txt(stim_on, stim_off, condition_label):
    # stim_on/off txt  to event
    on, off = np.atleast_1d(np.loadtxt(stim_on, ndmin=1)).ravel(), np.atleast_1d(np.loadtxt(stim_off, ndmin=1)).ravel()
    n = min(on.shape[0], off.shape[0])
    if n == 0: return pd.DataFrame(columns=["onset", "duration", "trial_type"])
    events = pd.DataFrame({"onset": on[:n].astype(float), "duration": np.maximum(off[:n] - on[:n], 0.01).astype(float), "trial_type": condition_label})
    return events.drop_duplicates(subset=["onset", "duration", "trial_type"]).reset_index(drop=True)

def dice_binary_pair(mask_a, mask_b):
    # standard dice formula
    a = np.asarray(mask_a, dtype=bool).ravel()
    b = np.asarray(mask_b, dtype=bool).ravel()
    n_a = int(np.count_nonzero(a))
    n_b = int(np.count_nonzero(b))
    inter = int(np.count_nonzero(a & b))
    both_empty = n_a == 0 and n_b == 0
    if n_a == 0 or n_b == 0:
        return 0.0, n_a, n_b, inter, both_empty
    denom = float(n_a + n_b)
    return (2.0 * float(inter)) / denom, n_a, n_b, inter, both_empty

def smooth_dir_name(smoothing_fwhm):
    # folder naming per smoothing
    return f"smooth-{smoothing_fwhm:g}".replace(".", "p")

def get_reference_template():
    # fixed filename if present, else whatever first nii is in template dir
    if config.TEMPLATE_IMG.exists(): return config.TEMPLATE_IMG
    template_dir = config.TEMPLATE_ROOT
    if not template_dir.exists(): return None
    for ext in ("*.nii.gz", "*.nii"):
        files = sorted(template_dir.glob(ext))
        if files: return files[0]
    return None

def get_brain_mask():
    return config.BRAIN_MASK_IMG if config.BRAIN_MASK_IMG.exists() else None  # None = no mask file

def nifti_axcodes(path):
    # RAS / LPS style string from affine for debugging orientation
    img = nib.load(str(path))
    return tuple(str(v) for v in nib.aff2axcodes(img.affine))

def nifti_is_strict_3d_volume(path):
    # Kill on relaxometry 2d files
    try:
        nii = nib.load(str(path))
        data = np.asanyarray(nii.dataobj, dtype=np.float32)
        if data.ndim == 5:
            return False
        if data.ndim == 4:
            data = data[..., 0]
        data = np.squeeze(data)
        if data.ndim == 2:
            return False
        if data.ndim != 3:
            return False
        if int(np.min(data.shape)) < 2:
            return False
        return True
    except (ValueError, OSError, TypeError):
        return False

def _load_3d(path, *, target_axcodes=None):
    # 3d volume + affine + voxel sizes
    nii = nib.load(str(path))
    data = np.asarray(nii.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    data = np.squeeze(data)
    if data.ndim != 3:
        raise ValueError(f"{path}: expected 3D-compatible volume, got {data.shape}.")
    aff = np.asarray(nii.affine, dtype=float)
    if target_axcodes is not None and tuple(str(v) for v in nib.aff2axcodes(aff)) != target_axcodes:
        
        # nib reorientation so ANTs and template agree on axis order
        cur = nib.orientations.io_orientation(aff)
        tgt = nib.orientations.axcodes2ornt(target_axcodes)
        xform = nib.orientations.ornt_transform(cur, tgt)
        data = nib.orientations.apply_orientation(data, xform)
        aff = np.asarray(aff @ nib.orientations.inv_ornt_aff(xform, data.shape), dtype=float)
    spacing = tuple(float(v) if float(v) > 0 and np.isfinite(v) else 1.0 for v in np.linalg.norm(aff[:3, :3], axis=0))
    return np.ascontiguousarray(data), aff, spacing

def numpy_affine_to_ants_3d(data, affine, *, force_direction=None):
    #  LPS flip matches load_nifti_as_ants_3d
    import ants
    aff = np.asarray(affine, dtype=float)
    spacing = tuple(float(v) if float(v) > 0 and np.isfinite(v) else 1.0 for v in np.linalg.norm(aff[:3, :3], axis=0))
    lps_aff = np.array(aff, dtype=float, copy=True)
    lps_aff[0, :] = -lps_aff[0, :]  # ANTs wants LPS-ish bookkeeping
    lps_aff[1, :] = -lps_aff[1, :]
    origin = (float(lps_aff[0, 3]), float(lps_aff[1, 3]), float(lps_aff[2, 3]))
    if force_direction is not None:
        direction = np.asarray(force_direction, dtype=float).reshape(3, 3)
    else:
        direction = np.asarray(lps_aff[:3, :3], dtype=float) / np.asarray(spacing, dtype=float)[np.newaxis, :]
        direction = np.where(np.isfinite(direction), direction, 0.0)
        if np.linalg.det(direction) == 0:
            direction = np.eye(3, dtype=float)
    arr = np.ascontiguousarray(np.asarray(data, dtype=np.float32))
    return ants.from_numpy(arr, origin=origin, spacing=spacing, direction=direction)

def load_nifti_as_ants_3d(path, *, target_axcodes=None, force_direction=None):
    #  steal template direction (PSL/LPS was a mess otherwise)
    if force_direction is not None:
        data, aff, _spacing = _load_3d(path)
    else:
        data, aff, _spacing = _load_3d(path, target_axcodes=target_axcodes)
    return numpy_affine_to_ants_3d(data, aff, force_direction=force_direction)

def save_ants_on_reference_grid(img, reference_path, out_path):
    # ants image to nifti on template grid
    ref = nib.load(str(reference_path))
    data = np.asarray(img.numpy(), dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"{out_path}: expected 3D ANTs image, got {data.shape}.")
    ref_shape = tuple(int(s) for s in ref.shape[:3])
    if tuple(data.shape) != ref_shape:
        raise ValueError(f"{out_path}: shape {data.shape} != reference {ref_shape}.")
    if config._env_bool("NEURO_NIFTI_SAVE_FLIP_K", False):  # optional axis-2 flip for display/axis convention checks
        data = np.ascontiguousarray(np.flip(data, axis=2))
        print(f"[support.nifti] NEURO_NIFTI_SAVE_FLIP_K: flipped axis 2 before save {out_path.name}", flush=True)
    affine = np.asarray(ref.affine, dtype=np.float64)
    saved = nib.Nifti1Image(np.ascontiguousarray(data), affine)
    zooms = ref.header.get_zooms()
    if len(zooms) >= 3:
        saved.header.set_zooms(tuple(float(zooms[i]) for i in range(3)))
   
    # nifti1 coords aligned to template
    _xform = nib.nifti1.xform_codes["aligned"]
    saved.set_sform(affine, code=_xform)
    saved.set_qform(affine, code=_xform)
    nib.save(saved, str(out_path))

def assert_study_template_volumes_ok():
    # cheap guard so registration doesnt die halfway with a cryptic ants error
    if not config.TEMPLATE_IMG.exists(): raise FileNotFoundError(f"Template missing: {config.TEMPLATE_IMG}")