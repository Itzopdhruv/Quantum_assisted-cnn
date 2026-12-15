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

Subject = Tuple[str, int]


def _natural_key(text: str):
    """Sort key that orders ``data_2`` before ``data_10``."""
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", text)]


def find_chunk_files(data_dir: str, pattern: str = "chunk_*.npz") -> List[str]:
    """Return every chunk file in ``data_dir``, in natural order."""
    files = glob.glob(os.path.join(data_dir, pattern))
    return sorted(files, key=lambda p: _natural_key(os.path.basename(p)))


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


def list_subjects(chunk_files: Sequence[str]) -> List[Subject]:
    """List every subject as ``(chunk_file, index_in_chunk)``."""
    subjects = []
    for chunk_file in chunk_files:
        with np.load(chunk_file) as npz:
            subjects.extend((chunk_file, i) for i in range(len(paired_keys(npz)[0])))
    return subjects


def split_subjects(
    subjects: Sequence[Subject], val_ratio: float = 0.1, test_ratio: float = 0.1
) -> Tuple[List[Subject], List[Subject], List[Subject]]:
    """Split the subjects into disjoint training, validation and test lists."""
    if val_ratio <= 0.0 or test_ratio <= 0.0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio and test_ratio must be positive and sum to less than 1.")
    if len(subjects) < 3:
        raise ValueError("At least three subjects are needed to build a train/val/test split.")

    num_val = max(1, int(len(subjects) * val_ratio))
    num_test = max(1, int(len(subjects) * test_ratio))
    num_train = len(subjects) - num_val - num_test
    return (
        list(subjects[:num_train]),
        list(subjects[num_train:num_train + num_val]),
        list(subjects[num_train + num_val:]),
    )


def load_subject(subject: Subject) -> Tuple[np.ndarray, np.ndarray]:
    """Return the ``(mri, seg)`` arrays of one subject, exactly as stored."""
    chunk_file, index = subject
    with np.load(chunk_file) as npz:
        data_keys, label_keys = paired_keys(npz)
        return npz[data_keys[index]], npz[label_keys[index]]


def iter_subjects(subjects: Sequence[Subject]) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """Yield ``(subject_id, mri, seg)`` for every subject."""
    for subject in subjects:
        stem = os.path.splitext(os.path.basename(subject[0]))[0]
        yield (f"{stem}/{subject[1]:04d}", *load_subject(subject))
