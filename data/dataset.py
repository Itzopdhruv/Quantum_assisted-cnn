"""PyTorch dataset that serves 3D multimodal MRI patches from BraTS chunk files."""

from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .chunks import Subject, load_subject
from .preprocessing import (
    crop_patch,
    random_flip_3d,
    sliding_window_starts,
    to_channels_first,
    to_class_indices,
    zscore_normalize,
)


class BraTS3DChunkDataset(Dataset):
    """Sliding-window patches of a list of BraTS subjects.

    A ``patch_size`` cube is moved with ``stride`` over every volume, and each
    position is one item. Patches are Z-score normalised with the statistics of
    the training cohort; random flips along all three axes are applied during
    training only.

    Returns:
        ``(mri, seg)`` with ``mri`` a ``float32`` tensor of shape
        ``(4, P, P, P)`` and ``seg`` an ``int64`` tensor of shape
        ``(P, P, P)`` with classes ``{0, 1, 2, 3}``.
    """

    def __init__(
        self,
        subjects: Sequence[Subject],
        mean: Sequence[float],
        std: Sequence[float],
        patch_size: int = 128,
        stride: int = 64,
        is_train: bool = True,
    ):
        if len(subjects) == 0:
            raise ValueError("BraTS3DChunkDataset received no subjects.")
        self.mean, self.std = mean, std
        self.patch_size = patch_size
        self.is_train = is_train

        self.samples: List[Tuple[Subject, Tuple[int, int, int]]] = []
        for subject in subjects:
            shape = load_subject(subject)[1].shape
            self.samples.extend((subject, start) for start in sliding_window_starts(shape, patch_size, stride))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        subject, start = self.samples[idx]
        mri, seg = load_subject(subject)
        mri, seg = crop_patch(to_channels_first(mri), seg, start, self.patch_size)
        mri = zscore_normalize(mri, self.mean, self.std)
        seg = to_class_indices(seg)
        if self.is_train:
            mri, seg = random_flip_3d(mri, seg)

        mri = torch.from_numpy(np.ascontiguousarray(mri, dtype=np.float32))
        seg = torch.from_numpy(np.ascontiguousarray(seg).astype(np.int64))
        return mri, seg
