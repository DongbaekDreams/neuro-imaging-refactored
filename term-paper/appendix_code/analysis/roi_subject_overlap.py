from itertools import combinations
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from . import config, support
from .support import dice_binary_pair

# group-map file names
_GROUP_FN = {
    "mean": "{c}_group_mean_z.nii.gz", "tstat": "{c}_group_tstat.nii.gz", "tstat_gt2": "{c}_group_tstat_gt2.nii.gz",
    "overlap_count": "{c}_group_overlap_count_zgt2.nii.gz", "overlap_ge2": "{c}_group_overlap_ge2_zgt2.nii.gz",
    "overlap_ge3": "{c}_group_overlap_ge3_zgt2.nii.gz", "mean_overlap_ge2": "{c}_group_mean_z_overlap_ge2.nii.gz",
}

def _load_group_map(contrast_name, smoothing_fwhm, *, map_source):
    if map_source not in _GROUP_FN:
        return None, None  # no filename template for this map_source key
    path = config.DERIVATIVES_ROOT / "group" / support.smooth_dir_name(smoothing_fwhm) / _GROUP_FN[map_source].format(c=contrast_name)
    if not path.exists():
        return None, None  # group map not built yet for this contrast/smooth
    nifti_img = nib.load(str(path))
    return nifti_img, nifti_img.get_fdata()

def _largest_clusters(data, min_z, max_clusters, min_size, max_size):
    labeled, n_components = ndimage.label(data > min_z)
    if n_components == 0: return []
    sizes = ndimage.sum(data > min_z, labeled, index=range(1, n_components + 1))
    cluster_masks = []
    for component_index in np.argsort(sizes)[::-1][:max_clusters]:  # iterate biggest connected components first
        component_size = int(sizes[component_index])
        if min_size <= component_size <= max_size:
            cluster_masks.append(labeled == int(component_index) + 1)  # keep clusters inside size bounds
    return cluster_masks

def _fallback_cluster_search(data, *, z_threshold, min_cluster_size, max_cluster_size, target_clusters, min_size_attempt_floor=1):
    # relaxed search ladder
    size_floor = max(1, int(min_size_attempt_floor))
    min_cluster_floor = max(max(1, int(min_size_attempt_floor)), int(min_cluster_size))
    attempts = [(float(z_threshold), min_cluster_floor), (max(2.5, float(z_threshold) - 0.5), min_cluster_floor), (max(2.0, float(z_threshold) - 1.0), max(size_floor, max(25, min_cluster_floor // 2))), (2.0, max(size_floor, max(20, min_cluster_floor // 2))),
        (1.5, max(size_floor, max(10, min_cluster_floor // 4))), (1.5, max(size_floor, max(5, min_cluster_floor // 8))), (1.5, max(size_floor, max(3, min_cluster_floor // 16))),
        (1.25, max(size_floor, max(2, min(5, min_cluster_floor // 20) or 2))), (1.0, size_floor), (0.75, size_floor), (0.5, size_floor), (0.25, size_floor)]
    best_clusters, best_attempt_params = [], attempts[0]
    for z_try, min_size in attempts:  # walk fallback settings from strict to loose
        min_size_clamped = max(size_floor, int(min_size))
        clusters = _largest_clusters(data, min_z=float(z_try), max_clusters=10, min_size=min_size_clamped, max_size=max_cluster_size)
        if len(clusters) > len(best_clusters): best_clusters, best_attempt_params = clusters, (float(z_try), int(min_size_clamped))  # track best attempt so far
        if len(clusters) >= target_clusters: return clusters[:target_clusters], float(z_try), int(min_size_clamped)  # stop once target count is reached
    return best_clusters[:target_clusters], float(best_attempt_params[0]), int(best_attempt_params[1])

def _subject_zmaps_for_contrast(contrast_name, smoothing_fwhm):
    smooth_dir = support.smooth_dir_name(smoothing_fwhm)
    subject_ids, zmap_arrays = [], []
    for subject_id in config.analysis_subjects():  # collect available subject maps
        zmap_path = config.GLM_WARPED_ROOT / f"sub-{subject_id}" / smooth_dir / f"{contrast_name}_zmap_template.nii.gz"
        if not zmap_path.is_file(): continue
        voxel_data = nib.load(str(zmap_path)).get_fdata()
        if voxel_data.ndim != 3: voxel_data = np.squeeze(voxel_data)
        zmap_arrays.append(voxel_data.astype(np.float32, copy=False))
        subject_ids.append(subject_id)
    return subject_ids, zmap_arrays

def _best_coverage_contrast(smoothing_fwhm, preferred):
    smooth_dir, subject_ids = support.smooth_dir_name(smoothing_fwhm), list(config.analysis_subjects())
    n_subjects = len(subject_ids)
    picked_contrast, best_file_count = preferred, -1
    for contrast in config.CONTRASTS:  # choose contrast with the best subject coverage
        n_with_zmap = sum((config.GLM_WARPED_ROOT / f"sub-{s}" / smooth_dir / f"{contrast}_zmap_template.nii.gz").is_file() for s in subject_ids)
        if n_with_zmap > best_file_count: best_file_count, picked_contrast = n_with_zmap, contrast
        if n_with_zmap == n_subjects: return contrast
    return picked_contrast

def _top_k_mask(z_map, brain_mask, k_fraction):
    k_fraction = float(np.clip(k_fraction, 0.001, 0.5))
    finite = brain_mask & np.isfinite(z_map)
    finite_values = z_map[finite]
    if finite_values.size == 0: return np.zeros_like(z_map, dtype=bool)
    return finite & (z_map >= float(np.quantile(finite_values, 1.0 - k_fraction)))  # keep only top-k intensity voxels

def _largest_connected_component(mask):
    labeled, n_components = ndimage.label(mask)
    if n_components == 0: return mask.astype(bool, copy=False)
    sizes = ndimage.sum(mask, labeled, index=range(1, n_components + 1))
    return labeled == int(np.argmax(sizes)) + 1

def _maybe_dilate(mask):
    connectivity = ndimage.generate_binary_structure(3, 1)
    labeled, n_components = ndimage.label(mask.astype(bool), structure=connectivity)
    if n_components <= 1: return mask.astype(bool, copy=False)
    return _largest_connected_component(ndimage.binary_dilation(mask.astype(bool), structure=connectivity, iterations=1))

def _cap_voxels_by_intensity(data, cluster, max_voxels):
    cluster = cluster.astype(bool, copy=False)
    if int(np.count_nonzero(cluster)) <= max_voxels: return cluster
    ranked = data.copy()
    ranked[~cluster] = -np.inf
    sort_order = np.argsort(-ranked.ravel())  # rank cluster voxels by descending intensity
    capped = np.zeros_like(cluster, dtype=bool)
    capped.ravel()[sort_order[:max_voxels]] = True
    return _largest_connected_component(capped & cluster)

def _mean_centroid_peak_distance_voxels(roi_mask, sub_maps):
    distances = []
    for z_map in sub_maps:  # one distance per subject map
        roi_finite = roi_mask & np.isfinite(z_map)
        if not np.any(roi_finite): continue
        peak_voxel = np.array(np.unravel_index(int(np.nanargmax(z_map)), z_map.shape), dtype=float)
        centroid = np.argwhere(roi_finite).mean(axis=0).astype(float)
        distances.append(float(np.linalg.norm(centroid - peak_voxel)))
    return float(np.mean(distances)) if distances else 0.0

def _proportion_freq_ge2_in_roi(freq, roi_mask):
    freq_ge1_mask = roi_mask.astype(bool) & (freq >= 1)
    denom_count = int(np.count_nonzero(freq_ge1_mask))
    if denom_count == 0: return 0.0
    return float(np.count_nonzero(roi_mask.astype(bool) & (freq >= 2))) / float(denom_count)

def _brain_mask_for_shape(shape):
    full_volume_mask = np.ones(shape, dtype=bool)
    mask_path = support.get_brain_mask()
    if mask_path is None:
        return full_volume_mask  # backup if brain mask missing from config
    brain_mask = nib.load(str(mask_path)).get_fdata() > 0
    if brain_mask.shape != shape:
        return full_volume_mask  # backup if mask shape doesnt match zmaps
    return brain_mask

def _subject_mean_z(stacked):
    mean_z = np.nanmean(stacked, axis=0)
    return np.where(np.isfinite(mean_z), mean_z, 0.0).astype(np.float32)

def _group_positive_clip(group_data):
    group_max_raw = np.nanmax(group_data)
    group_max = float(group_max_raw) if np.isfinite(group_max_raw) else 1.0
    group_positive = np.where(np.isfinite(group_data), np.clip(group_data, 0.0, None), 0.0).astype(np.float32)
    return group_positive, group_max

def _agreement_frequency_field(sub_maps, brain_mask, per_subject_z_min, top_k_fraction):
    # per-subject tighten pass
    per_subject_masks = [
        brain_mask & np.isfinite(z_map) & (z_map > per_subject_z_min[i]) & _top_k_mask(z_map, brain_mask, top_k_fraction)
        for i, z_map in enumerate(sub_maps)
    ]  # subject masks after z+topk
    overlap_count = np.sum([m.astype(np.int32) for m in per_subject_masks], axis=0)
    n_subjects = len(sub_maps)
    agreement_min_count = 3 if (n_subjects >= 3 and int(np.count_nonzero(overlap_count >= 3)) >= 30) else 2
    return overlap_count, agreement_min_count

def _weighted_consensus_z(mean_z, group_positive, group_max, overlap_count, agreement_min_count):
    return np.where(overlap_count >= agreement_min_count, np.maximum(mean_z, 0.0) * (1.0 + 0.35 * (group_positive / (group_max + 1e-6))), 0.0).astype(np.float32)

def _roi_masks_from_clusters(weighted, clusters, roi_names, smax, shape):
    clusters = sorted(clusters, key=lambda cluster_mask: int(np.count_nonzero(cluster_mask)), reverse=True)  # largest cluster -> ROI1
    blank = np.zeros(shape, dtype=bool)
    return {name: (_cap_voxels_by_intensity(weighted, _maybe_dilate(clusters[roi_index].astype(bool)), smax) if roi_index < len(clusters) else blank.copy())  # per-ROI mask assignment
        for roi_index, name in enumerate(roi_names)}

def _centroid_peak_row(roi_name, subject, mask, z_map):
    pts = np.argwhere(mask & np.isfinite(z_map))
    if not len(pts): return None
    peak = np.array(np.unravel_index(int(np.nanargmax(z_map)), z_map.shape), dtype=float)
    centroid = pts.mean(axis=0).astype(float)
    return {"roi": roi_name, "subject": subject, "peak_i": int(peak[0]), "peak_j": int(peak[1]), "peak_k": int(peak[2]), "roi_centroid_i": float(centroid[0]), "roi_centroid_j": float(centroid[1]),
        "roi_centroid_k": float(centroid[2]), "centroid_peak_distance_vox": float(np.linalg.norm(centroid - peak))}

def _derive_roi_summary_row(roi_name, contrast_name, smoothing_fwhm, z_used, min_sz, n_sub, total_voxels, counts, min_ps, agree, kp, zps, mask, sub_maps, smin, prop_freq_ge2):
    per_subject_in_roi = [mask & np.isfinite(z_map) for z_map in sub_maps]
    union_voxels = int(np.count_nonzero(np.logical_or.reduce(per_subject_in_roi))) if per_subject_in_roi else 0  # voxels present in any subject
    intersection_voxels = int(np.count_nonzero(np.logical_and.reduce(per_subject_in_roi))) if per_subject_in_roi else 0  # voxels present in all subjects
    return {
        "roi": roi_name, "contrast": contrast_name, "smoothing_fwhm": smoothing_fwhm, "z_threshold_used": float(z_used), "min_cluster_size_used": int(min_sz),
        "n_subject_maps_used": n_sub, "roi_total_voxels": total_voxels, "union_voxels": union_voxels, "intersection_voxels": intersection_voxels, "min_subject_voxels": int(min(counts)) if counts else 0,
        "max_subject_voxels": int(max(counts)) if counts else 0, "mean_subject_voxels": float(np.mean(counts)) if counts else 0.0,
        "all_subjects_ge_10_voxels": bool(counts) and min(counts) >= min_ps, "agreement_level_used": int(agree), "k_percent_used": float(kp * 100.0),
        "mean_subject_z_threshold": float(np.mean(zps)), "mean_centroid_peak_distance_voxels": float(_mean_centroid_peak_distance_voxels(mask, sub_maps)),
        "prop_freq_ge2_in_roi": float(prop_freq_ge2), "low_consistency_spatial": bool(total_voxels <= smin + 2 and prop_freq_ge2 >= 0.45),
    }

def derive_auditory_rois_from_group(contrast_name="complex_gt_baseline", smoothing_fwhm=2.0, z_threshold=3.5, min_cluster_size=50, max_cluster_fraction=0.25, map_source="mean_overlap_ge2"):
    # derive three ROI masks
    _ = (z_threshold, min_cluster_size)
    contrast_name = _best_coverage_contrast(smoothing_fwhm, contrast_name)
    nifti_img, group_data = _load_group_map(contrast_name, smoothing_fwhm, map_source=map_source)
    if nifti_img is None or group_data is None:
        return []
    shape = group_data.shape
    brain_mask = _brain_mask_for_shape(shape)
    subject_ids, sub_maps = _subject_zmaps_for_contrast(contrast_name, smoothing_fwhm)
    if not sub_maps or any(z_map.shape != shape for z_map in sub_maps): return []
    n_sub, min_ps, roi_names = len(sub_maps), 10, list(config.AUDITORY_ROIS)
    smin, smax = 30, 150
    mean_z = _subject_mean_z(np.stack(sub_maps, axis=0))
    group_positive, group_max = _group_positive_clip(group_data)
    per_subject_z_min = np.full(n_sub, float(config.ROI_DERIVE_SUBJECT_Z_THRESHOLD), dtype=np.float64)
    top_k_fraction = float(config.ROI_DERIVE_TOPK_PERCENT)
    overlap_count, agreement_min_count = _agreement_frequency_field(sub_maps, brain_mask, per_subject_z_min, top_k_fraction)
    weighted = _weighted_consensus_z(mean_z, group_positive, group_max, overlap_count, agreement_min_count)
    max_cluster_voxels = max(5000, int(np.prod(shape) * max_cluster_fraction))
    # find up to three stable clusters
    clusters, z_used, min_sz = _fallback_cluster_search(weighted, z_threshold=1.25, min_cluster_size=max(15, smin // 2), max_cluster_size=max_cluster_voxels, target_clusters=3,
        min_size_attempt_floor=max(12, smin // 2))
    roi_masks_by_name = _roi_masks_from_clusters(weighted, clusters, roi_names, smax, shape)
    written_paths, subject_diag_rows, centroid_rows, summary_rows = [], [], [], []
    config.ROI_ROOT.mkdir(parents=True, exist_ok=True)
    out_diag = config.DERIVATIVES_ROOT / "per_animal"
    out_diag.mkdir(parents=True, exist_ok=True)
    for roi_name in roi_names:  # write masks and diagnostics per ROI
        mask, total_voxels = roi_masks_by_name[roi_name], int(np.count_nonzero(roi_masks_by_name[roi_name]))
        # save mask + per-subject diagnostics
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), nifti_img.affine, nifti_img.header), str(config.ROI_ROOT / f"roi_{roi_name}.nii.gz"))
        written_paths.append(config.ROI_ROOT / f"roi_{roi_name}.nii.gz")
        per_subject_voxel_counts = [int(np.count_nonzero(mask & np.isfinite(z_map))) for z_map in sub_maps]  # subject voxel counts inside ROI
        for subject_id, z_map, n_voxels in zip(subject_ids, sub_maps, per_subject_voxel_counts, strict=True):  # subject-level diagnostic rows
            subject_diag_rows.append({"roi": roi_name, "subject": subject_id, "voxel_count": n_voxels, "roi_total_voxels": total_voxels, "fraction_of_roi": (float(n_voxels) / float(total_voxels)) if total_voxels else 0.0})
            row = _centroid_peak_row(roi_name, subject_id, mask, z_map)
            if row is not None: centroid_rows.append(row)
        summary_rows.append(_derive_roi_summary_row(roi_name, contrast_name, smoothing_fwhm, z_used, min_sz, n_sub, total_voxels, per_subject_voxel_counts, min_ps, agreement_min_count, top_k_fraction, per_subject_z_min, mask, sub_maps, smin,  # one summary row per ROI
            _proportion_freq_ge2_in_roi(overlap_count, mask)))
    pd.DataFrame(subject_diag_rows).to_csv(out_diag / "roi_derivation_subject_voxel_counts.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out_diag / "roi_derivation_summary.csv", index=False)
    pd.DataFrame(centroid_rows).to_csv(out_diag / "roi_centroid_peak_distances.csv", index=False)
    return written_paths

def _warped_map_path(subject, smoothing_fwhm, contrast, kind):
    # location of one warped map
    return config.GLM_WARPED_ROOT / f"sub-{subject}" / support.smooth_dir_name(smoothing_fwhm) / f"{contrast}_{kind}_template.nii.gz"

def _anchor_nonempty(path):
    if not path.is_file() or path.stat().st_size < 80: return False  # tiny or missing files are treated as empty
    try: return not pd.read_csv(path).empty
    except Exception: return False

def _load_nifti_3d(path):
    if not path.is_file():
        return None  # backup if warped map not on disk yet
    array_3d = nib.load(str(path)).get_fdata()
    if array_3d.ndim != 3: array_3d = np.squeeze(array_3d)  # tolerate singleton dimensions
    return array_3d.astype(float, copy=False)

def _roi_mask(roi_name):
    mask_path = config.ROI_ROOT / f"roi_{roi_name}.nii.gz"
    if not mask_path.is_file():
        return None  # backup if roi nifti not written yet
    data = nib.load(str(mask_path)).get_fdata()
    if data.ndim != 3: data = np.squeeze(data)  # tolerate singleton dimensions
    return data > 0

def _topk_mask_in_roi(z_map, roi_mask, k_frac):
    finite_in_roi = roi_mask & np.isfinite(z_map)
    n_in_roi = int(np.count_nonzero(finite_in_roi))
    if n_in_roi == 0: return np.zeros_like(z_map, dtype=bool)
    values_in_roi, k_keep = z_map[finite_in_roi], max(1, int(np.ceil(float(n_in_roi) * float(k_frac))))  # convert fraction to count
    largest_k_indices = np.argpartition(values_in_roi, -k_keep)[-k_keep:]  # indices of k largest values
    topk_mask = np.zeros_like(z_map, dtype=bool)
    topk_mask[tuple(np.argwhere(finite_in_roi)[largest_k_indices].T)] = True
    return topk_mask

def _corr_pair(map_a, map_b, roi_bool):
    map_a, map_b = map_a[roi_bool], map_b[roi_bool]
    both_finite = np.isfinite(map_a) & np.isfinite(map_b)  # use only voxels valid in both maps
    n_voxels = int(np.count_nonzero(both_finite))
    if n_voxels < 10: return None
    return float(np.nan_to_num(stats.pearsonr(map_a[both_finite], map_b[both_finite]).statistic, nan=0.0)), float(np.nan_to_num(stats.spearmanr(map_a[both_finite], map_b[both_finite]).statistic, nan=0.0)), n_voxels

def _roi_overlap_paths():
    out_dir = config.DERIVATIVES_ROOT / "per_animal"
    pairwise_csv, topk_csv, topk_summary_csv = (out_dir / name for name in ("roi_restricted_pairwise_dice.csv", "roi_restricted_topk_dice.csv", "roi_restricted_topk_summary.csv"))  # Dice outputs
    coverage_csv, effect_csv, preflight_csv = (out_dir / name for name in ("roi_restricted_roi_coverage.csv", "roi_restricted_effect_correlations.csv", "roi_restricted_preflight_availability.csv"))
    return {"out": out_dir, "fail": out_dir / "roi_overlap_compute_FAILURE.csv", "pair": pairwise_csv, "topk": topk_csv, "topk_sum": topk_summary_csv,
        "cov": coverage_csv, "eff": effect_csv, "pre": preflight_csv}

def _overlap_return_dict(paths, *, preflight_if_file=False):
    paths_by_key, preflight_path = paths, paths["pre"] if (not preflight_if_file or paths["pre"].is_file()) else None  # optional preflight path
    return {"pairwise_dice_csv": paths_by_key["pair"], "topk_dice_csv": paths_by_key["topk"], "topk_summary_csv": paths_by_key["topk_sum"], "coverage_csv": paths_by_key["cov"],
        "effect_correlations_csv": paths_by_key["eff"], "preflight_availability_csv": preflight_path}

def _touch_empty_roi_csvs(paths):
    empty_df = pd.DataFrame()
    for csv_path in (paths["pair"], paths["topk"], paths["topk_sum"], paths["cov"], paths["eff"], paths["pre"]):  # create placeholder CSVs
        if not csv_path.is_file(): empty_df.to_csv(csv_path, index=False)

def _all_auditory_roi_masks_nonempty():
    for roi_name in config.AUDITORY_ROIS:  # ensure each ROI exists and has voxels
        mask_bool = _roi_mask(roi_name)
        if mask_bool is None or int(np.count_nonzero(mask_bool)) == 0: return False
    return True

def _derive_rois_from_cfg_if_needed(cfg):
    primary_roi_path = config.ROI_ROOT / "roi_primary.nii.gz"
    if primary_roi_path.is_file() and _all_auditory_roi_masks_nonempty():
        return True  # reuse masks already on disk when they look valid
    derive_auditory_rois_from_group(
        contrast_name=str(cfg.get("derive_from_contrast", config.ROI_DERIVE_FROM_CONTRAST)),
        smoothing_fwhm=float(cfg.get("derive_smoothing_fwhm", config.ROI_DERIVE_SMOOTHING_FWHM)),
        z_threshold=float(cfg.get("derive_z_threshold", config.ROI_DERIVE_Z_THRESHOLD)),
        min_cluster_size=int(cfg.get("derive_min_cluster_size", 50)),
        max_cluster_fraction=float(cfg.get("derive_max_cluster_fraction", 0.25)),
        map_source=str(cfg.get("derive_map_source", config.ROI_DERIVE_MAP_SOURCE)),
    )
    return _all_auditory_roi_masks_nonempty()

def _overlap_subjects_from_cfg(cfg):
    req = cfg.get("required_subjects", config.REQUIRED_SUBJECTS)
    if not isinstance(req, list) or not req:
        req = list(config.REQUIRED_SUBJECTS)  # backup if cfg list missing or empty
    req = [str(x).strip() for x in req if str(x).strip()]
    return [s for s in config.analysis_subjects() if s in req] if req else list(config.analysis_subjects())

def _append_pairwise_dice(rows, masks, sub_list, base, metric_key, metric_value):
    for subject_index_a, subject_index_b in combinations(range(len(sub_list)), 2):  # all unique subject pairs
        subject_a_id, subject_b_id = sub_list[subject_index_a], sub_list[subject_index_b]
        dice, n_vox_a, n_vox_b, intersection_size, both_empty = dice_binary_pair(masks[subject_index_a], masks[subject_index_b])
        rows.append({**base, metric_key: metric_value, "subject_a": subject_a_id, "subject_b": subject_b_id, "dice": dice, "voxel_count_a": n_vox_a, "voxel_count_b": n_vox_b, "intersection_size": intersection_size, "both_empty": both_empty})

def _preflight_block_rows(subjects, smoothing_fwhm, contrast_candidates):
    return [{"subject": s, "contrast": c, "smoothing_fwhm": smoothing_fwhm, "has_zmap_template": _warped_map_path(s, smoothing_fwhm, c, "zmap").is_file(),  # zmap availability
        "has_effect_template": _warped_map_path(s, smoothing_fwhm, c, "effect_size").is_file()} for s in subjects for c in contrast_candidates]

def _first_contrast_all_maps(subjects, smoothing_fwhm, contrast_candidates):
    return next((c for c in contrast_candidates if all(_warped_map_path(s, smoothing_fwhm, c, "zmap").is_file() and _warped_map_path(s, smoothing_fwhm, c, "effect_size").is_file() for s in subjects)), "")  # first fully-covered contrast

def _aligned_z_effect_dicts(subjects, smoothing_fwhm, contrast):
    z_by_subject, effect_by_subject = {}, {}
    for subject_id in subjects:  # load aligned z + effect maps for each subject
        effect_path = _warped_map_path(subject_id, smoothing_fwhm, contrast, "effect_size")
        if not effect_path.is_file(): continue
        z_array, effect_array = _load_nifti_3d(_warped_map_path(subject_id, smoothing_fwhm, contrast, "zmap")), _load_nifti_3d(effect_path)
        if z_array is None or effect_array is None: continue
        z_by_subject[subject_id], effect_by_subject[subject_id] = z_array, effect_array
    if len(z_by_subject) < 2: return None
    ref_shape = next(iter(z_by_subject.values())).shape
    for subject_id in list(z_by_subject):  # drop subjects with mismatched shapes
        if effect_by_subject[subject_id].shape != ref_shape: z_by_subject.pop(subject_id, None); effect_by_subject.pop(subject_id, None)
    return (z_by_subject, effect_by_subject) if len(z_by_subject) >= 2 else None

def _append_coverage_rows(coverage_rows, row_base, roi_mask, subjects, zmaps):
    for subject_id, z_map in zip(subjects, zmaps, strict=True):  # coverage rows per subject
        roi_finite = roi_mask & np.isfinite(z_map)
        n_roi_voxels = int(np.count_nonzero(roi_finite))
        for threshold_label, z_cut in (("gt_1p5", 1.5), ("gt_2p0", 2.0)):  # two z-threshold cutoffs
            coverage_rows.append({**row_base, "subject": subject_id, "threshold_label": threshold_label, "z_cut": z_cut, "n_roi_voxels": n_roi_voxels, "n_suprathreshold_voxels": int(np.count_nonzero((z_map > z_cut) & roi_finite)),
                "roi_coverage_fraction": float(np.count_nonzero((z_map > z_cut) & roi_finite)) / float(n_roi_voxels) if n_roi_voxels else 0.0})

def _append_effect_corr_rows(effect_rows, row_base, roi_mask, subjects, effect_maps):
    indices_with_enough_voxels = [i for i, effect_map in enumerate(effect_maps) if int(np.count_nonzero(roi_mask & np.isfinite(effect_map))) >= 10]
    for subject_index_a, subject_index_b in combinations(indices_with_enough_voxels, 2):  # pairwise subject correlations
        subject_a_id, subject_b_id = subjects[subject_index_a], subjects[subject_index_b]
        corr_result = _corr_pair(effect_maps[subject_index_a], effect_maps[subject_index_b], roi_mask)
        if corr_result is None: continue
        pearson_r, spearman_r, n_voxels_used = corr_result
        effect_rows.append({**row_base, "subject_a": subject_a_id, "subject_b": subject_b_id, "pearson_r": pearson_r, "spearman_r": spearman_r, "n_voxels_used": n_voxels_used, "pearson_r_effect_size": pearson_r, "spearman_r_effect_size": spearman_r})
    for subject_index, subject_id in enumerate(subjects):  # subject vs leave-one-out mean
        other_effect_maps = [effect_maps[j] for j in range(len(effect_maps)) if j != subject_index]
        if not other_effect_maps: continue
        corr_result = _corr_pair(effect_maps[subject_index], np.nanmean(np.stack(other_effect_maps, axis=0), axis=0), roi_mask)
        if corr_result is None: continue
        leave_one_out_pearson, _, leave_one_out_n = corr_result
        effect_rows.append({**row_base, "subject_a": subject_id, "subject_b": "leave_one_out_mean", "pearson_r": leave_one_out_pearson, "spearman_r": 0.0, "n_voxels_used": leave_one_out_n, "pearson_r_effect_size": leave_one_out_pearson, "spearman_r_effect_size": 0.0})

def _accumulate_one_smoothing(pairwise_rows, topk_rows, coverage_rows, effect_rows, subjects, smoothing_fwhm, contrast, z_thresholds, topk_fractions):
    # collect per-ROI stats
    pair = _aligned_z_effect_dicts(subjects, smoothing_fwhm, contrast)
    if pair is None: return
    z_by_subject, effect_by_subject = pair
    ref_shape = next(iter(z_by_subject.values())).shape
    includes_nc4 = "NC4" in subjects
    for roi_name in config.AUDITORY_ROIS:  # compute all metrics for each ROI
        roi_mask = _roi_mask(roi_name)
        if roi_mask is None or roi_mask.shape != ref_shape or int(np.count_nonzero(roi_mask)) == 0: continue
        subjects_with_maps = [s for s in subjects if s in z_by_subject]  # subjects with valid aligned maps
        zmaps = [z_by_subject[s] for s in subjects_with_maps]
        effect_maps = [effect_by_subject[s] for s in subjects_with_maps]
        row_base = {"smoothing_fwhm": smoothing_fwhm, "contrast_used": contrast, "nc4_included": includes_nc4, "roi": roi_name}
        for z_threshold in z_thresholds: _append_pairwise_dice(pairwise_rows, [(np.isfinite(z_map) & roi_mask & (z_map > z_threshold)) for z_map in zmaps], subjects_with_maps, row_base, "z_threshold", z_threshold)  # thresholded Dice sweep
        for topk_fraction in topk_fractions: _append_pairwise_dice(topk_rows, [_topk_mask_in_roi(z_map, roi_mask, topk_fraction) for z_map in zmaps], subjects_with_maps, row_base, "top_k_fraction", topk_fraction)  # top-k Dice sweep
        _append_coverage_rows(coverage_rows, row_base, roi_mask, subjects_with_maps, zmaps)
        _append_effect_corr_rows(effect_rows, row_base, roi_mask, subjects_with_maps, effect_maps)

def _topk_summary_rows_from_topk_csv(path_topk):
    topk_df = pd.read_csv(path_topk) if path_topk.is_file() else pd.DataFrame()
    if topk_df.empty: return []
    summary_rows = []
    for group_key, group in topk_df.groupby(["smoothing_fwhm", "contrast_used", "nc4_included", "roi", "top_k_fraction", "subject_a"], dropna=False):  # collapse to one mean per subject
        dice_values = group["dice"].astype(float).tolist()
        fwhm_g, contrast_g, nc4_g, roi_g, topk_frac_g, subject_a_g = group_key
        summary_rows.append({"smoothing_fwhm": fwhm_g, "contrast_used": contrast_g, "nc4_included": nc4_g, "roi": roi_g, "top_k_fraction": topk_frac_g, "subject": subject_a_g, "mean_dice_to_others": float(np.mean(dice_values)) if dice_values else 0.0})
    return summary_rows

def run_roi_subject_overlap_analysis(cfg, *, force_recompute=False, skip_existing=True):
    # main overlap entrypoint
    paths = _roi_overlap_paths()
    paths["out"].mkdir(parents=True, exist_ok=True)
    # reuse cached overlap outputs when effect correlations csv already looks real
    if skip_existing and not force_recompute and _anchor_nonempty(paths["eff"]):
        return _overlap_return_dict(paths, preflight_if_file=True)
    subjects = _overlap_subjects_from_cfg(cfg)
    if len(subjects) < 2:  # pairwise metrics need at least two subjects
        _touch_empty_roi_csvs(paths)
        return _overlap_return_dict(paths)
    if not _derive_rois_from_cfg_if_needed(cfg):  # cannot proceed without ROI masks
        pd.DataFrame([{"reason": "roi masks empty"}]).to_csv(paths["fail"], index=False)
        return _overlap_return_dict(paths, preflight_if_file=True)
    contrast_candidates = list(cfg.get("contrast_candidates", list(config.CONTRASTS)))  # candidate contrasts to test
    smoothing_fwhm_list = list(map(float, cfg.get("smoothing_fwhm_values", config.SMOOTHING_FWHM_VALUES)))  # smoothing sweep
    z_dice_thresholds = list(map(float, cfg.get("z_dice_levels", config.Z_DICE_LEVELS)))  # z-threshold sweep
    topk_fraction_list = list(map(float, cfg.get("topk_fractions", config.TOPK_FRACTIONS)))  # top-k sweep
    pairwise_rows, topk_rows, coverage_rows, effect_rows, preflight_rows = [], [], [], [], []
    for smoothing_fwhm in smoothing_fwhm_list:  # run one full aggregation per smoothing level
        preflight_rows.extend(_preflight_block_rows(subjects, smoothing_fwhm, contrast_candidates))
        contrast_used = _first_contrast_all_maps(subjects, smoothing_fwhm, contrast_candidates)
        if not contrast_used: continue  # skip smoothing with no fully-covered contrast
        _accumulate_one_smoothing(pairwise_rows, topk_rows, coverage_rows, effect_rows, subjects, smoothing_fwhm, contrast_used, z_dice_thresholds, topk_fraction_list)
    if not pairwise_rows or not effect_rows:  # required result tables came out empty
        pd.DataFrame([{"reason": "pairwise/effect rows empty"}]).to_csv(paths["fail"], index=False)
        return _overlap_return_dict(paths, preflight_if_file=True)
    pd.DataFrame(preflight_rows).to_csv(paths["out"] / "roi_restricted_preflight_availability.csv", index=False)
    pd.DataFrame(pairwise_rows).to_csv(paths["pair"], index=False)
    pd.DataFrame(topk_rows).to_csv(paths["topk"], index=False)
    pd.DataFrame(coverage_rows).to_csv(paths["cov"], index=False)
    effect_df = pd.DataFrame(effect_rows)
    if effect_df.empty:  # effect correlation table ended up empty
        pd.DataFrame([{"reason": "effect rows empty"}]).to_csv(paths["fail"], index=False)
        return _overlap_return_dict(paths, preflight_if_file=True)
    effect_df.to_csv(paths["eff"], index=False)
    pd.DataFrame(_topk_summary_rows_from_topk_csv(paths["topk"])).to_csv(paths["topk_sum"], index=False)
    for stale_path in (paths["out"] / "roi_overlap_preflight_FAILURE.csv", paths["fail"]):  # cleanup stale failure files
        try: stale_path.unlink()
        except OSError: pass
    return _overlap_return_dict(paths)
