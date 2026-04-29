import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
APPENDIX_ROOT = HERE
PROJECT_ROOT = HERE  # appendix_code/; REPO_ROOT is APPENDIX_ROOT.parent.parent
REPO_ROOT = APPENDIX_ROOT.parent.parent
_APPENDIX_DATA = (APPENDIX_ROOT / "data").resolve()
_PROJECT_DATA = (REPO_ROOT / "Project" / "data").resolve()
_PROJECT_REFERENCE = (REPO_ROOT / "Project" / "data" / "reference").resolve()
_PROJECT_DERIVATIVES = (REPO_ROOT / "Project" / "derivatives").resolve()


def _raw_auditory_dir(data_root):
    return data_root / "raw_Crocodile_fMRI+_data" / "raw_Crocodile_fMRI _data" / "Auditory"


def _pick_data_root():
    # NEURO_DATA_ROOT overrides; else prefer appendix data when present, else Project/data (typical clone layout)
    env = os.environ.get("NEURO_DATA_ROOT", "").strip()
    if env:
        return Path(env).resolve()
    if _raw_auditory_dir(_APPENDIX_DATA).is_dir():
        return _APPENDIX_DATA
    if _raw_auditory_dir(_PROJECT_DATA).is_dir():
        return _PROJECT_DATA
    return _APPENDIX_DATA


DATA_ROOT = _pick_data_root()
AUDITORY_ROOT = _raw_auditory_dir(DATA_ROOT)
# data/reference study template + mask under DATA_ROOT/reference; NEURO_TEMPLATE_ROOT overrides
REFERENCE_DIR = (DATA_ROOT / "reference").resolve()


def _pick_derivatives_root():
    # NEURO_DERIVATIVES_ROOT overrides else use Project/derivatives when its tables are populated
    env = os.environ.get("NEURO_DERIVATIVES_ROOT", "").strip()
    if env:
        return Path(env).resolve()
    ec = _PROJECT_DERIVATIVES / "per_animal" / "roi_restricted_effect_correlations.csv"
    if ec.is_file() and ec.stat().st_size > 100:
        return _PROJECT_DERIVATIVES
    return (APPENDIX_ROOT / "derivatives").resolve()


DERIVATIVES_ROOT = _pick_derivatives_root()
FIGURES_ROOT = (APPENDIX_ROOT / "figures").resolve()
GLM_ROOT = DERIVATIVES_ROOT / "glm"
GLM_WARPED_ROOT = GLM_ROOT  # same tree as glm, warped stuff lives next to first level
ROI_ROOT = DERIVATIVES_ROOT / "rois"

# registration/GLM template+mask REFERENCE_DIR unless NEURO_TEMPLATE_ROOT is set
def _pick_template_root():
    env = os.environ.get("NEURO_TEMPLATE_ROOT", "").strip()
    if env:
        return Path(env).resolve()
    tpl = _PROJECT_REFERENCE / "croc_template_ants.nii.gz"
    if tpl.is_file():
        return _PROJECT_REFERENCE
    return REFERENCE_DIR


TEMPLATE_ROOT = _pick_template_root()
TEMPLATE_IMG = TEMPLATE_ROOT / "croc_template_ants.nii.gz"
BRAIN_MASK_IMG = TEMPLATE_ROOT / "croc_brain_mask.nii.gz"

# glm / first level
TR = 2.0
HIGH_PASS_CUTOFF_HZ = 1.0 / 128.0
HRF_MODEL = "glover"
SMOOTHING_FWHM_VALUES = [0.0, 2.0, 4.0, 6.0]
CONTRASTS = ("complex_gt_baseline", "simple_gt_baseline", "complex_gt_simple")
AUDITORY_ROIS = ("primary", "secondary", "high_order")
REQUIRED_SUBJECTS = ("NC2", "NC3", "NC4", "NC5")  # only these for the paper appendix

# roi overlap tables ROI_DERIVE_FROM_CONTRAST is the writeup ROI localizer contrast
Z_DICE_LEVELS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
TOPK_FRACTIONS = (0.01, 0.02, 0.05, 0.10)
ROI_DERIVE_FROM_CONTRAST = "complex_gt_baseline"
ROI_DERIVE_SMOOTHING_FWHM = 2.0
ROI_DERIVE_Z_THRESHOLD = 1.5
ROI_DERIVE_SUBJECT_Z_THRESHOLD = 1.5
ROI_DERIVE_TOPK_PERCENT = 0.02
ROI_DERIVE_MAP_SOURCE = "mean_overlap_ge2"

# registration: ANTs wiki example-derived call parameters adjusted from overlay QC
# https://github.com/ANTsX/ANTs/wiki/Anatomy-of-an-antsRegistration-call
REG_AFF_METRIC_BINS = 64
REG_AFF_SAMPLING_RATE = 0.25
REG_RIGID_ITS = (500, 250, 100, 0)
REG_AFFINE_ITS = (1000, 500, 250, 100)
REG_AFF_SHRINK = (8, 4, 2, 1)
REG_AFF_SMOOTH = (3, 2, 1, 0)
REG_SYN_METRIC = "CC"
REG_SYN_SAMPLING = 4
REG_SYN_DEFAULT_ITS = (80, 60, 40, 20)
REG_SYN_GRAD_STEP = 0.08
REG_SYN_FLOW_SIGMA = 3.0
REG_SYN_TOTAL_SIGMA = 0.0


def _env_bool(name, default):
    # read a yes/no flag
    v = os.environ.get(name, "").strip().lower()
    if v == "":
        return default
    return v in ("1", "true", "yes", "on")

def registration_syn_iterations():
    # optional override: NEURO_SYN_ITERATIONS comma list, e.g. 80,60,40,20 for shorter SyN
    raw = os.environ.get("NEURO_SYN_ITERATIONS", "").strip()
    if not raw:
        return REG_SYN_DEFAULT_ITS
    parts = tuple(int(x.strip()) for x in raw.split(","))
    if len(parts) != 4:
        return REG_SYN_DEFAULT_ITS
    return parts
