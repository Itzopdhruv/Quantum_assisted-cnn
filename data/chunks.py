"""Helpers for the preprocessed BraTS chunk files.

Each chunk is a ``chunk_XXX.npz`` archive that holds several patients. Patient
``i`` is stored as a pair of arrays:

* ``data_i``  : the multimodal MRI volume, ``(H, W, D, 4)`` or ``(4, H, W, D)``,
  with modalities ordered ``[T1, T1ce, T2, FLAIR]``;
* ``label_i`` : the voxel-wise segmentation mask, ``(H, W, D)``, with BraTS
  labels ``{0, 1, 2, 4}``.

``scripts/preprocess_brats.py`` produces chunks in this format.
"""

import glob
import os
import re
from typing import Iterator, List, Sequence, Tuple

import numpy as np


def _natural_key(text: str):
    """Sort key that orders ``data_2`` before ``data_10``."""
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", text)]


def find_chunk_files(data_dir: str, pattern: str = "chunk_*.npz") -> List[str]:
    """Return every chunk file in ``data_dir``, in natural order."""
    files = glob.glob(os.path.join(data_dir, pattern))
    return sorted(files, key=lambda p: _natural_key(os.path.basename(p)))


def split_chunk_files(chunk_files: Sequence[str], val_split: float = 0.2) -> Tuple[List[str], List[str]]:
    """Split chunk files into training and validation lists.

    The split is made at the chunk level, so every patient belongs to exactly one
    subset and no patient appears in both. The last ``val_split`` fraction of the
    sorted chunks is kept for validation.
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split must be in (0, 1), got {val_split}")
    if len(chunk_files) < 2:
        raise ValueError("At least two chunk files are needed to build a train/val split.")

    num_train = int(len(chunk_files) * (1.0 - val_split))
    num_train = min(max(num_train, 1), len(chunk_files) - 1)
    return list(chunk_files[:num_train]), list(chunk_files[num_train:])


def paired_keys(npz: np.lib.npyio.NpzFile) -> Tuple[List[str], List[str]]:
    """Return the matching ``(data_keys, label_keys)`` of an opened chunk."""
    data_keys = sorted((k for k in npz.files if "data" in k.lower()), key=_natural_key)
    label_keys = sorted((k for k in npz.files if "label" in k.lower()), key=_natural_key)
    if len(data_keys) != len(label_keys):
        raise ValueError(
            f"Chunk {getattr(npz, 'fid', '')} holds {len(data_keys)} volumes "
            f"but {len(label_keys)} labels."
        )
    return data_keys, label_keys


def count_volumes(chunk_file: str) -> int:
    """Number of patients stored in a chunk."""
    with np.load(chunk_file) as npz:
        return len(paired_keys(npz)[0])


def iter_chunk_volumes(chunk_files: Sequence[str]) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """Yield ``(volume_id, mri, seg)`` for every patient in ``chunk_files``.

    ``mri`` is returned exactly as stored (not yet normalised or transposed).
    """
    for chunk_file in chunk_files:
        with np.load(chunk_file) as npz:
            data_keys, label_keys = paired_keys(npz)
            stem = os.path.splitext(os.path.basename(chunk_file))[0]
            for data_key, label_key in zip(data_keys, label_keys):
                yield f"{stem}/{data_key}", npz[data_key], npz[label_key]
