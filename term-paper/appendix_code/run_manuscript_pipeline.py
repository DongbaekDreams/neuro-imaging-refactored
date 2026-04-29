import argparse


def run_reg_and_warp():
    from analysis import config as analysis_config
    from analysis import glm_first_level, template_group
    from analysis.template_group import get_subject_transforms, register_subject_to_template

    for subject in analysis_config.REQUIRED_SUBJECTS:
        for fwhm in analysis_config.SMOOTHING_FWHM_VALUES:
            glm_first_level.fit_subject_glm(subject=subject, smoothing_fwhm=fwhm)

        # dont redo if already exist
        if get_subject_transforms(subject) is None:
            register_subject_to_template(subject)

        for fwhm in analysis_config.SMOOTHING_FWHM_VALUES:
            template_group.warp_subject_zmaps_to_template(subject, fwhm)

    for fwhm in analysis_config.SMOOTHING_FWHM_VALUES:
        for contrast in analysis_config.CONTRASTS:
            template_group.compute_group_summary(contrast, fwhm)

def run_metrics():
    from analysis import config as analysis_config, roi_subject_overlap, template_group

    # dict mirrors config for explicit roi_subject_overlap inputs
    roi_cfg = {
        "required_subjects": list(analysis_config.REQUIRED_SUBJECTS),
        "contrast_candidates": list(analysis_config.CONTRASTS),
        "smoothing_fwhm_values": list(analysis_config.SMOOTHING_FWHM_VALUES),
        "z_dice_levels": list(analysis_config.Z_DICE_LEVELS),
        "topk_fractions": list(analysis_config.TOPK_FRACTIONS),
        "derive_from_contrast": analysis_config.ROI_DERIVE_FROM_CONTRAST,
        "derive_smoothing_fwhm": analysis_config.ROI_DERIVE_SMOOTHING_FWHM,
        "derive_map_source": analysis_config.ROI_DERIVE_MAP_SOURCE,
    }
    roi_subject_overlap.run_roi_subject_overlap_analysis(roi_cfg, force_recompute=False, skip_existing=True)
    template_group.run_write_summary()

def run_figs():
    from analysis import plot_writeup_manuscript_figures

    out_dir = plot_writeup_manuscript_figures.default_writeup_out_dir()
    print("[pipeline] writeup figures (matplotlib) ...", flush=True)
    for p in plot_writeup_manuscript_figures.run_writeup_figures(out_dir):
        print(p, flush=True)
    print("[pipeline] figures done.", flush=True)

def main():
    run_reg_and_warp()
    run_metrics()
    run_figs()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("all", "figures"),
        default="all",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.stage == "figures":
        run_figs()
    else:
        main()