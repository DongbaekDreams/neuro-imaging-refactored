import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage, stats

from . import config, support
from .support import get_reference_template, load_nifti_as_ants_3d, nifti_axcodes, save_ants_on_reference_grid

_antspy = None

def _ants():  # lazy: defer antspyx import until registration/warp
    global _antspy
    if _antspy is None:
        import ants

        _antspy = ants
    return _antspy

_SIMPLE_ANAT_TO_TEMPLATE = {"rigid": ("Rigid", "anat_to_template_simple_rigid_"), "similarity": ("Similarity", "anat_to_template_simple_similarity_")}

def _fwd_ok(transform_files):
    # ANTs fwd chain should be only mats + warps (+ optional h5); anything else means a bad/partial folder
    if not transform_files:
        return False
    mat_files = [f for f in transform_files if str(f).lower().endswith(".mat")]
    warp_files = [f for f in transform_files if str(f).endswith("Warp.nii.gz") and not str(f).endswith("Warped.nii.gz")]
    stray_files = [f for f in transform_files if f not in mat_files and f not in warp_files and not str(f).lower().endswith(".h5")]
    return not stray_files and len(mat_files) <= 1

def _find_fwd(transforms_dir, prefix):
    def filename_ok_for_fwd_chain(path):
        name = path.name
        return name.endswith(".mat") or name.endswith(".h5") or (name.endswith("Warp.nii.gz") and not name.endswith("Warped.nii.gz"))

    files = [f for f in transforms_dir.glob(prefix + "*") if "Inverse" not in f.name and filename_ok_for_fwd_chain(f)]
    if not files:
        return None
    mat_files = sorted([f for f in files if f.suffix.lower() == ".mat"], key=lambda path: path.name)
    non_mat_transform_files = sorted([f for f in files if f.suffix.lower() != ".mat"], key=lambda path: path.name, reverse=True)
    return [str(path) for path in (non_mat_transform_files + mat_files)]

def _replace_chain(transforms_dir, prefix, chain):
    for p in transforms_dir.glob(prefix + "*"):
        if p.is_file():
            try: p.unlink()
            except OSError: pass
    return [str(shutil.copyfile(s, transforms_dir / f"{prefix}{i:02d}_{Path(s).name}")) for i, s in enumerate(chain)]

def _aff_reg(fixed, moving, kind, its, outpfx):
    return _ants().registration(
        fixed=fixed, moving=moving, type_of_transform=kind, aff_metric="mattes",
        aff_sampling=config.REG_AFF_METRIC_BINS, aff_random_sampling_rate=config.REG_AFF_SAMPLING_RATE,
        aff_iterations=its, aff_shrink_factors=config.REG_AFF_SHRINK,
        aff_smoothing_sigmas=config.REG_AFF_SMOOTH, outprefix=outpfx, singleprecision=True, verbose=False)

def _run0(subject):
    runs = [r for r in support.find_auditory_runs() if r.subject == subject and r.anat_path]
    return sorted(runs, key=lambda r: (r.experiment, str(r.run_path)))[0] if runs else None

def _get_subject_anat(subject):
    run = _run0(subject)
    return Path(run.anat_path) if run and run.anat_path else None

def register_subject_to_template(subject, func_to_anat_transform="SyNBoldAff"):
    template_path = get_reference_template()
    run = _run0(subject)
    anat_path = Path(run.anat_path) if run and run.anat_path else None
    func_ref_path = None
    if run:
        img = nib.load(str(run.run_path))
        if img.ndim == 3:
            func_ref_path = run.run_path
        else:
            func_ref_path = config.DERIVATIVES_ROOT / "transforms" / f"sub-{subject}" / "func_ref_vol.nii.gz"
            func_ref_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(img.get_fdata()[..., 0], img.affine, img.header), str(func_ref_path))
    if template_path is None or not template_path.exists() or anat_path is None or func_ref_path is None:
        return None
    transforms_dir = config.DERIVATIVES_ROOT / "transforms" / f"sub-{subject}"
    transforms_dir.mkdir(parents=True, exist_ok=True)
    template_img = load_nifti_as_ants_3d(Path(template_path))
    template_axcodes = nifti_axcodes(Path(template_path))
    tpl_direction = np.asarray(template_img.direction, dtype=float).reshape(3, 3)
    # steal template direction cos anat headers dont match template in practice
    anat_img = load_nifti_as_ants_3d(Path(anat_path), force_direction=tpl_direction)
    if config.BRAIN_MASK_IMG.exists():
        template_mask = load_nifti_as_ants_3d(Path(config.BRAIN_MASK_IMG), target_axcodes=template_axcodes)
    else:
        # backup if no brain mask nifti: rough skull-strip from template intensity
        try:
            template_mask = _ants().iMath_get_largest_component(_ants().get_mask(template_img))
        except Exception:
            template_mask = _ants().get_mask(template_img)
    try:
        anat_mask = _ants().iMath_get_largest_component(_ants().get_mask(anat_img))
    except Exception:
        anat_mask = _ants().get_mask(anat_img)
    use_mask = config._env_bool("NEURO_REGISTRATION_USE_BRAIN_MASK", True)
    template_reg = template_img * template_mask if use_mask else template_img * 1.0
    anat_reg = anat_img * anat_mask if use_mask else anat_img * 1.0
    if config._env_bool("NEURO_REGISTRATION_HISTOGRAM_MATCH", False):
        anat_reg = _ants().histogram_match_image(anat_reg, template_reg)
    # optional fast path: rigid/similarity only (see env NEURO_REGISTRATION_SIMPLE_LINEAR)
    simple_linear_env = os.environ.get("NEURO_REGISTRATION_SIMPLE_LINEAR", "").strip().lower()
    simple_linear_mode = simple_linear_env if simple_linear_env in _SIMPLE_ANAT_TO_TEMPLATE else None
    if simple_linear_mode in _SIMPLE_ANAT_TO_TEMPLATE:
        transform_kind, outfile_prefix = _SIMPLE_ANAT_TO_TEMPLATE[simple_linear_mode]
        rigid_similarity_result = _aff_reg(template_reg, anat_reg, transform_kind, config.REG_RIGID_ITS, str(transforms_dir / outfile_prefix))
        anat_fwd = _replace_chain(transforms_dir, outfile_prefix, list(rigid_similarity_result["fwdtransforms"]))
    else:
        affine_result = _aff_reg(template_reg, anat_reg, "Affine", config.REG_AFFINE_ITS, str(transforms_dir / "anat_to_template_affine_"))
        syn_only_result = _ants().registration(
            fixed=template_reg, moving=anat_reg, type_of_transform="SyNOnly",
            initial_transform=list(affine_result["fwdtransforms"]), syn_metric=config.REG_SYN_METRIC,
            syn_sampling=config.REG_SYN_SAMPLING, reg_iterations=config.registration_syn_iterations(),
            grad_step=config.REG_SYN_GRAD_STEP, flow_sigma=config.REG_SYN_FLOW_SIGMA,
            total_sigma=config.REG_SYN_TOTAL_SIGMA, mask=template_mask if use_mask else None,
            moving_mask=anat_mask if use_mask else None, mask_all_stages=False,
            outprefix=str(transforms_dir / "anat_to_template_syn_"), singleprecision=True, verbose=False)
        anat_fwd = _replace_chain(transforms_dir, "anat_to_template_selected_", list(syn_only_result["fwdtransforms"]))
    anat_warped = _ants().apply_transforms(fixed=template_img, moving=anat_img, transformlist=anat_fwd, interpolator="linear")
    save_ants_on_reference_grid(anat_warped, Path(template_path), transforms_dir / "qc_selected_applyTransforms.nii.gz")
    func_ref_img = load_nifti_as_ants_3d(Path(func_ref_path), force_direction=tpl_direction)
    anat_brain = anat_img * anat_mask
    try:
        func_to_anat_result = _ants().registration(fixed=anat_brain, moving=func_ref_img, type_of_transform=str(func_to_anat_transform), outprefix=str(transforms_dir / "func_to_anat_"))
    except Exception:
        # backup if bold-to-anat SyN fails: rigid alignment only
        func_to_anat_result = _ants().registration(fixed=anat_brain, moving=func_ref_img, type_of_transform="Rigid", outprefix=str(transforms_dir / "func_to_anat_"))
    func_fwd = _replace_chain(transforms_dir, "func_to_anat_selected_", list(func_to_anat_result["fwdtransforms"]))
    _replace_chain(transforms_dir, "func_to_anat_", func_fwd)
    return {"anat_to_template_fwd": anat_fwd, "func_to_anat_fwd": func_fwd}

def get_subject_transforms(subject):
    transforms_dir = config.DERIVATIVES_ROOT / "transforms" / f"sub-{subject}"
    if not transforms_dir.exists(): return None
    simple_linear_env = os.environ.get("NEURO_REGISTRATION_SIMPLE_LINEAR", "").strip().lower()
    simple_linear_mode = simple_linear_env if simple_linear_env in _SIMPLE_ANAT_TO_TEMPLATE else None
    anat_fwd = _find_fwd(transforms_dir, _SIMPLE_ANAT_TO_TEMPLATE[simple_linear_mode][1]) if simple_linear_mode else None
    if not _fwd_ok(anat_fwd):
        for prefix in ("anat_to_template_selected_", "anat_to_template_syn_", "anat_to_template_affine_", "anat_to_template_"):
            anat_fwd = _find_fwd(transforms_dir, prefix)
            if _fwd_ok(anat_fwd): break
    func_fwd = _find_fwd(transforms_dir, "func_to_anat_") or _find_fwd(transforms_dir, "func_to_anat_selected_")
    if not _fwd_ok(anat_fwd) or not _fwd_ok(func_fwd):
        return None
    return {"anat_to_template_fwd": anat_fwd, "func_to_anat_fwd": func_fwd}

def _ants_nonempty_stats(ants_image):
    # cheap sanity check after warp: min/max, fraction nonzero among finite voxels, count finite
    arr = np.asarray(ants_image.numpy(), dtype=float)
    finite_mask = np.isfinite(arr)
    n_finite = int(np.count_nonzero(finite_mask))
    if n_finite == 0:
        return float("nan"), float("nan"), 0.0, 0
    finite_values = arr[finite_mask]
    fraction_nonzero = float(np.count_nonzero(np.abs(finite_values) > 1e-8) / finite_values.size)
    return float(finite_values.min()), float(finite_values.max()), fraction_nonzero, n_finite


def warp_subject_zmaps_to_template(subject, smoothing_fwhm, contrast_names=None, map_suffixes=None):
    if contrast_names is None: contrast_names = list(config.CONTRASTS)
    if map_suffixes is None: map_suffixes = ["zmap", "effect_size"]

    template_path = get_reference_template()
    if template_path is None or not template_path.exists():
        return []

    transforms = get_subject_transforms(subject)
    if transforms is None:
        reg = register_subject_to_template(subject)
        if reg is None:
            return []
        transforms = reg

    anat_path = _get_subject_anat(subject)
    if anat_path is None:
        return []

    smooth_str = support.smooth_dir_name(smoothing_fwhm)
    glm_dir = config.GLM_ROOT / f"sub-{subject}" / smooth_str
    warped_dir = config.GLM_WARPED_ROOT / f"sub-{subject}" / smooth_str
    if not glm_dir.exists():
        return []
    warped_dir.mkdir(parents=True, exist_ok=True)

    template_img = load_nifti_as_ants_3d(Path(template_path))
    tpl_direction = np.asarray(template_img.direction, dtype=float).reshape(3, 3)
    # same direction trick as registration so apply_transforms chain lines up
    anat_img = load_nifti_as_ants_3d(Path(anat_path), force_direction=tpl_direction)
    func_to_anat = transforms["func_to_anat_fwd"]
    anat_to_template = transforms["anat_to_template_fwd"]
    written = []

    for name in contrast_names:
        for map_suffix in map_suffixes:
            native_map_path = glm_dir / f"{name}_{map_suffix}.nii.gz"
            if not native_map_path.exists():
                continue
            out_path = warped_dir / f"{name}_{map_suffix}_template.nii.gz"

            native_ants = load_nifti_as_ants_3d(native_map_path, force_direction=tpl_direction)
            map_in_anat = _ants().apply_transforms(fixed=anat_img, moving=native_ants, transformlist=func_to_anat, interpolator="linear")
            map_in_template = _ants().apply_transforms(fixed=template_img, moving=map_in_anat, transformlist=anat_to_template, interpolator="linear")
            _min_v, max_abs, fraction_nonzero, n_finite = _ants_nonempty_stats(map_in_template)
            if n_finite == 0 or fraction_nonzero <= 1e-6 or not np.isfinite(max_abs) or abs(max_abs) <= 1e-6:
                raise RuntimeError(f"Warped map is empty/near-empty for sub-{subject} {smooth_str} {name} ({map_suffix}).")
            save_ants_on_reference_grid(map_in_template, Path(template_path), out_path)
            written.append(out_path)

    return written

def _collect_subject_maps(contrast_name, smoothing_fwhm):
    # prefer template-space zmap
    root = config.GLM_WARPED_ROOT
    if not root.exists():
        return []
    paths = []
    allowed = set(config.REQUIRED_SUBJECTS)
    for sub_dir in sorted(root.glob("sub-*")):
        subject_id = sub_dir.name.removeprefix("sub-")
        if subject_id not in allowed: continue
        smooth_dir = sub_dir / support.smooth_dir_name(smoothing_fwhm)
        zmap_template = smooth_dir / f"{contrast_name}_zmap_template.nii.gz"
        zmap_native = config.GLM_ROOT / sub_dir.name / smooth_dir.name / f"{contrast_name}_zmap.nii.gz"
        if zmap_template.exists():
            paths.append(zmap_template)
        elif zmap_native.exists():
            paths.append(zmap_native)
    return paths

def compute_group_summary(contrast_name, smoothing_fwhm):
    paths = _collect_subject_maps(contrast_name, smoothing_fwhm)
    if not paths:
        return {}

    subject_imgs = [nib.load(str(path)) for path in paths]
    # each voxel has one z (or nan outside brain) per animal
    stacked_z = np.stack([img.get_fdata() for img in subject_imgs], axis=-1)

    brain_mask_path = support.get_brain_mask()
    brain_mask_bool = None
    if brain_mask_path is not None:
        mask_img = nib.load(str(brain_mask_path))
        brain_mask_bool = mask_img.get_fdata() > 0
        if brain_mask_bool.shape != stacked_z.shape[:3]:
            brain_mask_bool = None  # backup if mask grid doesnt match glm outputs

    if brain_mask_bool is not None:
        stacked_z[~brain_mask_bool, :] = np.nan

    mean_z_per_voxel = np.nanmean(stacked_z, axis=-1)
    group_tstat_per_voxel = np.asarray(stats.ttest_1samp(stacked_z, popmean=0.0, axis=-1, nan_policy="omit").statistic, dtype=float)
    group_t_threshold = 2.0
    group_tstat_above_threshold = np.where(np.isfinite(group_tstat_per_voxel) & (group_tstat_per_voxel > group_t_threshold), group_tstat_per_voxel, 0.0)

    # per subject voxel counts toward overlap if that subject's z is above 2
    per_subject_z_above_2 = np.isfinite(stacked_z) & (stacked_z > 2.0)
    n_subjects_z_above_2 = np.sum(per_subject_z_above_2, axis=-1).astype(np.int16)
    at_least_two_subjects = (n_subjects_z_above_2 >= 2).astype(np.uint8)
    at_least_three_subjects = (n_subjects_z_above_2 >= 3).astype(np.uint8)
    mean_z_where_at_least_two = np.where(at_least_two_subjects > 0, mean_z_per_voxel, 0.0)

    ref_img = subject_imgs[0]
    mean_img = nib.Nifti1Image(mean_z_per_voxel, ref_img.affine, ref_img.header)
    t_img = nib.Nifti1Image(np.nan_to_num(group_tstat_per_voxel, nan=0.0), ref_img.affine, ref_img.header)
    t_thr_img = nib.Nifti1Image(group_tstat_above_threshold, ref_img.affine, ref_img.header)
    overlap_count_img = nib.Nifti1Image(n_subjects_z_above_2, ref_img.affine, ref_img.header)
    overlap_ge2_img = nib.Nifti1Image(at_least_two_subjects, ref_img.affine, ref_img.header)
    overlap_ge3_img = nib.Nifti1Image(at_least_three_subjects, ref_img.affine, ref_img.header)
    mean_overlap_ge2_img = nib.Nifti1Image(mean_z_where_at_least_two, ref_img.affine, ref_img.header)

    out_dir = config.DERIVATIVES_ROOT / "group" / support.smooth_dir_name(smoothing_fwhm)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = contrast_name
    output_paths = {
        "mean": out_dir / f"{stem}_group_mean_z.nii.gz",
        "tstat": out_dir / f"{stem}_group_tstat.nii.gz",
        "tstat_gt2": out_dir / f"{stem}_group_tstat_gt2.nii.gz",
        "overlap_count": out_dir / f"{stem}_group_overlap_count_zgt2.nii.gz",
        "overlap_ge2": out_dir / f"{stem}_group_overlap_ge2_zgt2.nii.gz",
        "overlap_ge3": out_dir / f"{stem}_group_overlap_ge3_zgt2.nii.gz",
        "mean_overlap_ge2": out_dir / f"{stem}_group_mean_z_overlap_ge2.nii.gz",
    }
    for key, out_img in (
        ("mean", mean_img),
        ("tstat", t_img),
        ("tstat_gt2", t_thr_img),
        ("overlap_count", overlap_count_img),
        ("overlap_ge2", overlap_ge2_img),
        ("overlap_ge3", overlap_ge3_img),
        ("mean_overlap_ge2", mean_overlap_ge2_img),
    ):
        nib.save(out_img, str(output_paths[key]))
    return output_paths


def build_group_smoothing_summary(*, contrasts=config.CONTRASTS, smoothing_levels=tuple(config.SMOOTHING_FWHM_VALUES)):
    subjects = list(config.REQUIRED_SUBJECTS)

    def group_output_dir(smoothing_fwhm):
        return config.DERIVATIVES_ROOT / "group" / support.smooth_dir_name(smoothing_fwhm)

    def subject_has_warped_zmap(subject_id, contrast, smoothing_fwhm):
        return (config.GLM_WARPED_ROOT / f"sub-{subject_id}" / support.smooth_dir_name(smoothing_fwhm) / f"{contrast}_zmap_template.nii.gz").is_file()

    brain_mask_bool = None
    brain_mask_path = support.get_brain_mask()
    if brain_mask_path is not None and brain_mask_path.is_file():
        brain_mask_bool = nib.load(str(brain_mask_path)).get_fdata() > 0

    def load_volume_masked_to_brain(path):
        if not path.is_file():
            return None
        voxels = nib.load(str(path)).get_fdata()
        if voxels.ndim != 3:
            voxels = np.squeeze(voxels)
        if brain_mask_bool is not None and brain_mask_bool.shape == voxels.shape:
            voxels = np.where(brain_mask_bool, voxels, np.nan)
        return voxels.astype(np.float32, copy=False)

    effect_path = config.DERIVATIVES_ROOT / "per_animal" / "roi_restricted_effect_correlations.csv"
    try:
        effect_df = pd.read_csv(effect_path) if effect_path.is_file() else pd.DataFrame()
    except Exception:
        effect_df = pd.DataFrame()

    rows = []
    for contrast in contrasts:
        for smoothing_fwhm in smoothing_levels:
            group_dir = group_output_dir(smoothing_fwhm)
            # same basenames as compute_group_summary() 
            path_overlap_ge2 = group_dir / f"{contrast}_group_overlap_ge2_zgt2.nii.gz"  # 1 if >=2 subjects had z>2
            path_overlap_ge3 = group_dir / f"{contrast}_group_overlap_ge3_zgt2.nii.gz"  # 1 if >=3 subjects had z>2
            path_overlap_count = group_dir / f"{contrast}_group_overlap_count_zgt2.nii.gz"  # per-voxel how many subjects z>2
            path_group_t_gt2 = group_dir / f"{contrast}_group_tstat_gt2.nii.gz"  # group t, zeroed where t<=2
            path_mean_z_overlap_ge2 = group_dir / f"{contrast}_group_mean_z_overlap_ge2.nii.gz"  # mean z only in overlap-ge2 mask

            vol_overlap_ge2 = load_volume_masked_to_brain(path_overlap_ge2)
            vol_overlap_ge3 = load_volume_masked_to_brain(path_overlap_ge3)
            vol_overlap_count = load_volume_masked_to_brain(path_overlap_count)
            vol_group_t_gt2 = load_volume_masked_to_brain(path_group_t_gt2)
            vol_mean_z_overlap_ge2 = load_volume_masked_to_brain(path_mean_z_overlap_ge2)

            mask_overlap_ge2_positive = np.isfinite(vol_overlap_ge2) & (vol_overlap_ge2 > 0) if vol_overlap_ge2 is not None else None
            mask_overlap_ge3_positive = np.isfinite(vol_overlap_ge3) & (vol_overlap_ge3 > 0) if vol_overlap_ge3 is not None else None
            n_voxels_overlap_ge2 = int(np.count_nonzero(mask_overlap_ge2_positive)) if mask_overlap_ge2_positive is not None else 0
            n_voxels_overlap_ge3 = int(np.count_nonzero(mask_overlap_ge3_positive)) if mask_overlap_ge3_positive is not None else 0
            n_voxels_group_t_gt2 = int(np.count_nonzero(np.isfinite(vol_group_t_gt2) & (vol_group_t_gt2 > 2.0))) if vol_group_t_gt2 is not None else 0

            def count_clusters(mask_bool):
                if mask_bool is None or not np.any(mask_bool):
                    return 0, 0
                labeled, n_labels = ndimage.label(mask_bool.astype(np.uint8))
                if n_labels <= 0:
                    return 0, 0
                sizes = np.atleast_1d(np.asarray(ndimage.sum(mask_bool, labeled, index=np.arange(1, n_labels + 1, dtype=np.int32)), dtype=np.int64))
                return int(sizes.size), int(sizes.max()) if sizes.size else (0, 0)

            n_clusters_overlap_ge2, largest_cluster_overlap_ge2 = count_clusters(mask_overlap_ge2_positive)
            mask_group_t_gt2_positive = (np.isfinite(vol_group_t_gt2) & (vol_group_t_gt2 > 2.0)) if vol_group_t_gt2 is not None else None
            if mask_group_t_gt2_positive is not None and not np.any(mask_group_t_gt2_positive):
                mask_group_t_gt2_positive = None
            n_clusters_t_gt2, largest_cluster_t_gt2 = count_clusters(mask_group_t_gt2_positive)

            can_mean_z = (
                vol_mean_z_overlap_ge2 is not None
                and vol_overlap_ge2 is not None
                and np.any(np.isfinite(vol_mean_z_overlap_ge2) & np.isfinite(vol_overlap_ge2) & (vol_overlap_ge2 > 0))
            )
            mean_z_inside_overlap_ge2 = (
                float(np.nanmean(vol_mean_z_overlap_ge2[np.isfinite(vol_mean_z_overlap_ge2) & np.isfinite(vol_overlap_ge2) & (vol_overlap_ge2 > 0)]))
                if can_mean_z
                else float("nan")
            )
            n_voxels_count_ge2 = int(np.count_nonzero(np.isfinite(vol_overlap_count) & (vol_overlap_count >= 2))) if vol_overlap_count is not None else 0

            subjects_with_zmap = [s for s in subjects if subject_has_warped_zmap(s, contrast, smoothing_fwhm)]
            n_subjects_here = len(subjects_with_zmap)
            nc4_included = "NC4" in subjects_with_zmap
            cohort_label = ",".join(subjects_with_zmap) if subjects_with_zmap else ""

            if effect_df.empty or "smoothing_fwhm" not in effect_df.columns:
                mean_pairwise_effect_r = float("nan")
            else:
                effect_row_mask = (
                    (effect_df["contrast_used"].astype(str) == contrast)
                    & (pd.to_numeric(effect_df["smoothing_fwhm"], errors="coerce") == float(smoothing_fwhm))
                    & (effect_df["subject_b"].astype(str) != "leave_one_out_mean")
                )
                effect_subset = effect_df[effect_row_mask]
                primary_roi_rows = effect_subset[effect_subset["roi"].astype(str) == "primary"] if ("roi" in effect_subset.columns) else pd.DataFrame()
                rows_for_mean_r = primary_roi_rows if not primary_roi_rows.empty else effect_subset
                mean_pairwise_effect_r = (
                    float(pd.to_numeric(rows_for_mean_r["pearson_r"], errors="coerce").mean())
                    if ("pearson_r" in rows_for_mean_r.columns and not rows_for_mean_r.empty)
                    else float("nan")
                )

            rows.append({
                "contrast": contrast,
                "smoothing_fwhm": float(smoothing_fwhm),
                "n_subjects": n_subjects_here,
                "nc4_included": bool(nc4_included),
                "subjects_included": cohort_label,
                "overlap_ge2_voxels": n_voxels_overlap_ge2,
                "overlap_ge3_voxels": n_voxels_overlap_ge3,
                "overlap_count_ge2_subjects_voxels": n_voxels_count_ge2,
                "group_tstat_gt2_voxels": n_voxels_group_t_gt2,
                "overlap_ge2_n_clusters": n_clusters_overlap_ge2,
                "largest_cluster": largest_cluster_overlap_ge2,
                "largest_cluster_overlap_ge2_voxels": largest_cluster_overlap_ge2,
                "group_tstat_gt2_n_clusters": n_clusters_t_gt2,
                "largest_cluster_group_tstat_gt2_voxels": largest_cluster_t_gt2,
                "mean_z_in_overlap_ge2": mean_z_inside_overlap_ge2,
                "mean_pairwise_effect_corr": mean_pairwise_effect_r,
                "paths_ok": all(
                    path.is_file() for path in (path_overlap_ge2, path_overlap_ge3, path_group_t_gt2, path_overlap_count)
                ),
            })
    return pd.DataFrame(rows)

def run_write_summary():
    out_dir = config.DERIVATIVES_ROOT / "per_animal"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = build_group_smoothing_summary()
    out_csv = out_dir / "group_level_smoothing_summary.csv"
    df.to_csv(out_csv, index=False)
    return out_csv