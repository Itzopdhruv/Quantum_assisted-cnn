"""Volume-level preprocessing and augmentation for multimodal 3D MRI."""

import random
from typing import Optional, Tuple

import numpy as np

NUM_MODALITIES = 4
MODALITIES = ("t1", "t1ce", "t2", "flair")
FLAIR_INDEX = MODALITIES.index("flair")


def to_channels_first(mri: np.ndarray) -> np.ndarray:
    """Return ``mri`` as ``(4, H, W, D)``, accepting ``(H, W, D, 4)`` as well."""
    if mri.ndim != 4:
        raise ValueError(f"Expected a 4D MRI volume, got shape {mri.shape}")
    if mri.shape[0] == NUM_MODALITIES:
        return mri
    if mri.shape[-1] == NUM_MODALITIES:
        return np.ascontiguousarray(mri.transpose(3, 0, 1, 2))
    raise ValueError(f"Could not find the modality axis (size 4) in shape {mri.shape}")


def zscore_normalize(mri: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalise each modality over its non-zero (brain) voxels.

    Background voxels (intensity 0) stay at 0, so the skull-stripped
    background does not bias the statistics.

    Args:
        mri: Channels-first volume of shape ``(C, H, W, D)``.
    """
    normalized = np.zeros(mri.shape, dtype=np.float32)
    for c in range(mri.shape[0]):
        channel = mri[c].astype(np.float32, copy=False)
        brain = channel > 0
        if brain.any():
            values = channel[brain]
            normalized[c][brain] = (values - values.mean()) / (values.std() + eps)
    return normalized


def pad_to_size(mri: np.ndarray, seg: Optional[np.ndarray], size: int):
    """Zero-pad the spatial axes (end side) so every axis is at least ``size``."""
    pads = [max(0, size - s) for s in mri.shape[1:]]
    if not any(pads):
        return mri, seg
    mri = np.pad(mri, [(0, 0)] + [(0, p) for p in pads], mode="constant")
    if seg is not None:
        seg = np.pad(seg, [(0, p) for p in pads], mode="constant")
    return mri, seg


def crop_patch(
    mri: np.ndarray, seg: np.ndarray, patch_size: int, random_crop: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop a cubic ``patch_size`` patch (random or centred) from a padded volume."""
    mri, seg = pad_to_size(mri, seg, patch_size)
    _, h, w, d = mri.shape

    if random_crop:
        starts = [np.random.randint(0, s - patch_size + 1) for s in (h, w, d)]
    else:
        starts = [(s - patch_size) // 2 for s in (h, w, d)]

    sh, sw, sd = starts
    ps = patch_size
    mri_patch = mri[:, sh:sh + ps, sw:sw + ps, sd:sd + ps]
    seg_patch = seg[sh:sh + ps, sw:sw + ps, sd:sd + ps]
    return mri_patch, seg_patch


def random_flip_3d(mri: np.ndarray, seg: np.ndarray, p: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Independently flip each spatial axis with probability ``p``."""
    for axis in range(3):
        if random.random() < p:
            mri = np.flip(mri, axis=axis + 1)
            seg = np.flip(seg, axis=axis)
    return mri, seg
