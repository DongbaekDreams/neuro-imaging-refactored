import json
import nibabel as nib
import numpy as np
from nilearn.glm.first_level import FirstLevelModel

from . import config, support


def fit_subject_glm(subject, smoothing_fwhm):
    run_list = [r for r in support.find_auditory_runs() if r.subject == subject]
    if not run_list:
        return

    model = FirstLevelModel(
        t_r=config.TR,
        slice_time_ref=0.5,
        hrf_model=config.HRF_MODEL,
        high_pass=config.HIGH_PASS_CUTOFF_HZ,
        smoothing_fwhm=smoothing_fwhm,
        noise_model="ar1",
        standardize=False,
        signal_scaling=0,
        minimize_memory=False,)

    bold_imgs, event_lists = [], []
    for run in run_list:
        if run.stim_on_path is None or run.stim_off_path is None:continue

        # use folder name as condition label
        condition = "complex" if "bach" in run.experiment.lower() else "simple"
        bold_imgs.append(support.load_img(run.run_path))
        event_lists.append(
            support.build_events_from_stim_txt(run.stim_on_path, run.stim_off_path, condition))
    if not bold_imgs: return

    model = model.fit(bold_imgs, event_lists)
    out_dir = config.GLM_ROOT / f"sub-{subject}" / support.smooth_dir_name(smoothing_fwhm)
    out_dir.mkdir(parents=True, exist_ok=True)

    design_matrices = list(model.design_matrices_)
    has_complex = any("complex" in dm.columns for dm in design_matrices)
    has_simple = any("simple" in dm.columns for dm in design_matrices)

    def contrast_weights(weight_fn):
        # one weight vector per run, same column order as that run's design matrix
        return [
            np.array([weight_fn(col) for col in dm.columns.tolist()], dtype=float)
            for dm in design_matrices]

    contrasts = {}
    if has_complex:
        contrasts["complex_gt_baseline"] = contrast_weights(lambda col: 1.0 if col == "complex" else 0.0)
    if has_simple:
        contrasts["simple_gt_baseline"] = contrast_weights(lambda col: 1.0 if col == "simple" else 0.0)
    if has_complex and has_simple:
        contrasts["complex_gt_simple"] = contrast_weights(
            lambda col: 1.0 if col == "complex" else (-1.0 if col == "simple" else 0.0))

    for contrast_name, weights in contrasts.items():
        support.save_img(
            model.compute_contrast(weights, output_type="z_score"),
            out_dir / f"{contrast_name}_zmap.nii.gz",)
        support.save_img(
            model.compute_contrast(weights, output_type="effect_size"),
            out_dir / f"{contrast_name}_effect_size.nii.gz",)

    # NC4 only has complex runs
    if not (has_complex and not has_simple):
        return
    complex_zmap_path = out_dir / "complex_gt_baseline_zmap.nii.gz"
    if not complex_zmap_path.is_file():
        return
    reference_nii = nib.load(str(complex_zmap_path))
    spatial_shape = tuple(int(x) for x in reference_nii.shape[:3])
    # every voxel set to the same small number for shape
    placeholder_voxels = np.full(spatial_shape, np.float32(1e-4), dtype=np.float32)
    for_json = {
        "subject": subject,
        "smoothing_fwhm": float(smoothing_fwhm),
        "reason": "no simple runs",
        "interpretation": "placeholder only",
    }
    for contrast_name in ("simple_gt_baseline", "complex_gt_simple"):
        nib.save(
            nib.Nifti1Image(placeholder_voxels, reference_nii.affine, reference_nii.header),
            str(out_dir / f"{contrast_name}_zmap.nii.gz"),
        )
        nib.save(
            nib.Nifti1Image(placeholder_voxels, reference_nii.affine, reference_nii.header),
            str(out_dir / f"{contrast_name}_effect_size.nii.gz"),
        )
        (out_dir / f"{contrast_name}_NONESTIMABLE_PLACEHOLDER.json").write_text(
            json.dumps({**for_json, "contrast": contrast_name}, separators=(",", ":")),
            encoding="utf-8",
        )
