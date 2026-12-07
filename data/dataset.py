"""PyTorch dataset that serves 3D multimodal MRI patches from BraTS chunk files."""

from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .chunks import count_volumes, paired_keys
from .preprocessing import crop_patch, random_flip_3d, to_channels_first, zscore_normalize


class BraTS3DChunkDataset(Dataset):
    """Patient-level dataset over preprocessed BraTS chunk files.

    Every item is one patient. The full volume is Z-score normalised per
    modality, then a ``patch_size`` cube is cropped from it:

    * training: random crop plus random flips along all three axes;
    * validation: deterministic centre crop, no augmentation.

    Returns:
        ``(mri, seg)`` with ``mri`` a ``float32`` tensor of shape
        ``(4, P, P, P)`` and ``seg`` an ``int64`` tensor of shape ``(P, P, P)``.
    """

    def __init__(self, chunk_files: Sequence[str], patch_size: int = 128, is_train: bool = True):
        if len(chunk_files) == 0:
            raise ValueError("BraTS3DChunkDataset received no chunk files.")
        self.chunk_files = list(chunk_files)
        self.patch_size = patch_size
        self.is_train = is_train

        self.samples: List[Tuple[str, int]] = []
        for chunk_file in self.chunk_files:
            for local_idx in range(count_volumes(chunk_file)):
                self.samples.append((chunk_file, local_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def _load_volume(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        chunk_file, local_idx = self.samples[idx]
        with np.load(chunk_file) as npz:
            data_keys, label_keys = paired_keys(npz)
            mri = npz[data_keys[local_idx]]
            seg = npz[label_keys[local_idx]]
        return to_channels_first(mri), seg

    def __getitem__(self, idx: int):
        mri, seg = self._load_volume(idx)
        mri = zscore_normalize(mri)

        mri, seg = crop_patch(mri, seg, self.patch_size, random_crop=self.is_train)
        if self.is_train:
            mri, seg = random_flip_3d(mri, seg)

        mri = torch.from_numpy(np.ascontiguousarray(mri, dtype=np.float32))
        seg = torch.from_numpy(np.ascontiguousarray(seg).astype(np.int64))
        return mri, seg
