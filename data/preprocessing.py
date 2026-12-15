"""Volume-level preprocessing and augmentation for multimodal 3D MRI."""

import itertools
import random
from typing import Iterable, List, Optional, Sequence, Tuple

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


def to_class_indices(seg: np.ndarray) -> np.ndarray:
    """Map the BraTS labels ``{0, 1, 2, 4}`` to the classes ``{0, 1, 2, 3}``."""
    return np.where(seg == 4, 3, seg)


def to_brats_labels(classes: np.ndarray) -> np.ndarray:
    """Map the classes ``{0, 1, 2, 3}`` back to the BraTS labels ``{0, 1, 2, 4}``."""
    return np.where(classes == 3, 4, classes)


def compute_intensity_stats(volumes: Iterable[np.ndarray]) -> Tuple[List[float], List[float]]:
    """Mean and standard deviation of each modality over the brain voxels of ``volumes``.

    Args:
        volumes: Channels-first volumes of the training cohort.
    """
    count, total, total_sq = np.zeros(NUM_MODALITIES), np.zeros(NUM_MODALITIES), np.zeros(NUM_MODALITIES)
    for mri in volumes:
        for c in range(NUM_MODALITIES):
            values = mri[c][mri[c] > 0].astype(np.float64)
            count[c] += values.size
            total[c] += values.sum()
            total_sq[c] += np.square(values).sum()
    mean = total / np.maximum(count, 1)
    std = np.sqrt(np.maximum(total_sq / np.maximum(count, 1) - mean**2, 0.0))
    return mean.tolist(), std.tolist()


def zscore_normalize(
    mri: np.ndarray, mean: Sequence[float], std: Sequence[float], clip: float = 5.0, eps: float = 1e-8
) -> np.ndarray:
    """Z-score normalise each modality and clip to ``[-clip, clip]`` standard deviations.

    Background voxels (intensity 0) stay at 0.

    Args:
        mri: Channels-first volume of shape ``(C, H, W, D)``.
        mean: Per-modality mean of the training cohort.
        std: Per-modality standard deviation of the training cohort.
    """
    normalized = np.zeros(mri.shape, dtype=np.float32)
    for c in range(mri.shape[0]):
        brain = mri[c] > 0
        normalized[c][brain] = np.clip((mri[c][brain] - mean[c]) / (std[c] + eps), -clip, clip)
    return normalized


def sliding_window_starts(shape: Sequence[int], patch_size: int, stride: int) -> List[Tuple[int, int, int]]:
    """Corner positions of the cubic windows moved over a volume with ``stride``."""
    axes = [range(0, max(size - patch_size, 0) + 1, stride) for size in shape]
    return list(itertools.product(*axes))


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
    mri: np.ndarray, seg: np.ndarray, start: Sequence[int], patch_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop the cubic ``patch_size`` patch whose corner is ``start``."""
    mri, seg = pad_to_size(mri, seg, patch_size)
    window = tuple(slice(s, s + patch_size) for s in start)
    return mri[(slice(None), *window)], seg[window]


def random_flip_3d(mri: np.ndarray, seg: np.ndarray, p: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Independently flip each spatial axis with probability ``p``."""
    for axis in range(3):
        if random.random() < p:
            mri = np.flip(mri, axis=axis + 1)
            seg = np.flip(seg, axis=axis)
    return mri, seg
