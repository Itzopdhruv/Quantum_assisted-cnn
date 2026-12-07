"""Reading raw BraTS 2021 cases from NIfTI files.

A BraTS 2021 case directory looks like::

    BraTS2021_00000/
        BraTS2021_00000_t1.nii.gz
        BraTS2021_00000_t1ce.nii.gz
        BraTS2021_00000_t2.nii.gz
        BraTS2021_00000_flair.nii.gz
        BraTS2021_00000_seg.nii.gz      (training data only)
"""

import glob
import os
from typing import Optional, Tuple

import numpy as np

from .preprocessing import MODALITIES


def _find_file(case_dir: str, suffix: str) -> Optional[str]:
    for ext in (".nii.gz", ".nii"):
        matches = glob.glob(os.path.join(case_dir, f"*_{suffix}{ext}"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise FileNotFoundError(f"Several '*_{suffix}{ext}' files in {case_dir}: {matches}")
    return None


def load_brats_case(case_dir: str, load_seg: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray], "object"]:
    """Load one BraTS case.

    Returns:
        ``(mri, seg, reference_image)`` where ``mri`` is ``(4, H, W, D)``
        float32 with modalities ``[T1, T1ce, T2, FLAIR]``, ``seg`` is the
        ``(H, W, D)`` uint8 label map (``None`` if absent or not requested),
        and ``reference_image`` is the FLAIR ``nibabel`` image, whose affine and
        header are reused when saving predictions.
    """
    import nibabel as nib

    volumes, reference = [], None
    for modality in MODALITIES:
        path = _find_file(case_dir, modality)
        if path is None:
            raise FileNotFoundError(f"Missing '{modality}' volume in {case_dir}")
        image = nib.load(path)
        volumes.append(np.asarray(image.dataobj, dtype=np.float32))
        if modality == "flair":
            reference = image

    shapes = {v.shape for v in volumes}
    if len(shapes) != 1:
        raise ValueError(f"Modalities of {case_dir} have different shapes: {shapes}")
    mri = np.stack(volumes, axis=0)

    seg = None
    if load_seg:
        seg_path = _find_file(case_dir, "seg")
        if seg_path is not None:
            seg = np.asarray(nib.load(seg_path).dataobj).astype(np.uint8)
            if seg.shape != mri.shape[1:]:
                raise ValueError(f"Segmentation shape {seg.shape} does not match MRI shape {mri.shape[1:]}")
    return mri, seg, reference


def save_segmentation(seg: np.ndarray, reference_image, path: str) -> None:
    """Save a label map as NIfTI, using the geometry of ``reference_image``."""
    import nibabel as nib

    header = reference_image.header.copy()
    header.set_data_dtype(np.uint8)
    image = nib.Nifti1Image(seg.astype(np.uint8), reference_image.affine, header)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    nib.save(image, path)
