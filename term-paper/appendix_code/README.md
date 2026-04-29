# Appendix code (term paper)
This folder holds the Python used to regenerate the manuscript pipeline outputs: first-level GLM, anatomy-to-template registration, warping contrasts into template space, group summaries, ROI metrics, and the write-up figures.

**Run** (from `term-paper/appendix_code`, with your environment activated):

```text
python run_manuscript_pipeline.py
```

The script runs all stages in sequence. **ANTsPy** (`pip install antspyx`) is required; registration, template build, and the timecourse step import `ants`.

**Layout:** inputs live under `data/` (see `analysis/config.py` for paths, including the template and brain mask under `data/reference/`). Outputs go to `derivatives/` and `figures/`.

**Environment:** Python 3.12 and dependencies are listed in `pyproject.toml`
