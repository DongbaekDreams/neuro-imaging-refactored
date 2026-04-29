import os
import ants
from . import config
from .support import load_nifti_as_ants_3d, nifti_is_strict_3d_volume

template_build_iterations = 4
between_subjects_pairwise_transform = "SyNCC"

def write_study_template_and_mask():
    # itk threads
    if "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS" not in os.environ:
        os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(max(1, (os.cpu_count() or 1) - 1))
    first = {}
    root = config.AUDITORY_ROOT
    # one anat per subject under auditory
    for exp in sorted(root.iterdir()) if root.is_dir() else []:
        if not exp.is_dir():
            continue
        for sub in sorted(exp.iterdir()):
            if not sub.is_dir() or sub.name in first:
                continue
            an = sub / "anat"
            if not an.is_dir():
                continue
            for pat in ("*.nii.gz", "*.nii"):
                hit = sorted(an.glob(pat))
                if hit:
                    first[sub.name] = hit[0]
                    break

    # dup subject across exps whoever comes first in sort order wins
    paths = [p for p in sorted(first.values(), key=lambda x: x.as_posix()) if nifti_is_strict_3d_volume(p)]
    vols = []
    for p in paths:
        im = load_nifti_as_ants_3d(p)
        m = ants.iMath_get_largest_component(ants.get_mask(im))
        im = ants.mask_image(im, m, level=1, binarize=False)
        vols.append(im)
    ref = config.REFERENCE_DIR
    # writes here not whatever NEURO_TEMPLATE_ROOT says
    ref.mkdir(parents=True, exist_ok=True)
    # population template from anats
    tpl = ants.build_template(
        initial_template=vols[0], image_list=vols, iterations=int(template_build_iterations), gradient_step=0.2, blending_weight=0.75,
        useNoRigid=False, type_of_transform=str(between_subjects_pairwise_transform))
    tpath, mpath = ref / "croc_template_ants.nii.gz", ref / "croc_brain_mask.nii.gz"
    ants.image_write(tpl, str(tpath))
    try:
        mask = ants.brain_extraction(tpl, modality="t1")["brain_mask"]
    except Exception:
        # backup if brain_extraction missing
        mask = ants.iMath_get_largest_component(ants.get_mask(tpl))
    ants.image_write(mask, str(mpath))
    print(tpath, mpath, sep="\n")

if __name__ == "__main__":
    write_study_template_and_mask()