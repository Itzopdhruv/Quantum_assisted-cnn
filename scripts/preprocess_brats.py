"""Convert the raw BraTS 2021 training data into ``chunk_XXX.npz`` files.

Each chunk stores ``--cases_per_chunk`` patients as ``data_XXXX``
(``(H, W, D, 4)`` float32, modalities ``[T1, T1ce, T2, FLAIR]``) and
``label_XXXX`` (``(H, W, D)`` uint8). Intensities are stored raw.
Z-score normalisation happens on the fly in the dataset.

Usage:
    python scripts/preprocess_brats.py \
        --brats_dir /path/to/BraTS2021_Training_Data \
        --output_dir ./preprocessed_data
"""

import argparse
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.nifti import load_brats_case  # noqa: E402

VALID_LABELS = {0, 1, 2, 4}


def parse_args():
    p = argparse.ArgumentParser(description="Pack BraTS 2021 NIfTI cases into compressed .npz chunks.")
    p.add_argument("--brats_dir", required=True, help="Folder holding one sub-folder per BraTS case.")
    p.add_argument("--output_dir", required=True, help="Where to write chunk_XXX.npz files.")
    p.add_argument("--cases_per_chunk", type=int, default=20,
                   help="Patients per chunk (each case is ~140 MB in RAM while packing).")
    p.add_argument("--max_cases", type=int, default=None, help="Use only the first N cases (sorted by ID).")
    return p.parse_args()


def list_cases(brats_dir: str):
    cases = sorted(
        os.path.join(brats_dir, name)
        for name in os.listdir(brats_dir)
        if os.path.isdir(os.path.join(brats_dir, name))
    )
    if not cases:
        raise FileNotFoundError(f"No case folders found in {brats_dir}")
    return cases


def write_chunk(path: str, mris, segs):
    arrays = {}
    for i, (mri, seg) in enumerate(zip(mris, segs)):
        arrays[f"data_{i:04d}"] = mri.transpose(1, 2, 3, 0)  # (H, W, D, 4)
        arrays[f"label_{i:04d}"] = seg
    np.savez_compressed(path, **arrays)


def main():
    args = parse_args()
    if args.cases_per_chunk < 1:
        raise ValueError("--cases_per_chunk must be at least 1")
    os.makedirs(args.output_dir, exist_ok=True)

    cases = list_cases(args.brats_dir)
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    chunk_idx, mris, segs, skipped = 0, [], [], []
    for case_dir in tqdm(cases, desc="Packing cases"):
        try:
            mri, seg, _ = load_brats_case(case_dir, load_seg=True)
        except (FileNotFoundError, ValueError) as err:
            skipped.append((os.path.basename(case_dir), str(err)))
            continue
        if seg is None:
            skipped.append((os.path.basename(case_dir), "no segmentation file"))
            continue
        unexpected = set(np.unique(seg).tolist()) - VALID_LABELS
        if unexpected:
            skipped.append((os.path.basename(case_dir), f"unexpected labels {sorted(unexpected)}"))
            continue

        mris.append(mri)
        segs.append(seg)
        if len(mris) == args.cases_per_chunk:
            write_chunk(os.path.join(args.output_dir, f"chunk_{chunk_idx:03d}.npz"), mris, segs)
            chunk_idx, mris, segs = chunk_idx + 1, [], []

    if mris:
        write_chunk(os.path.join(args.output_dir, f"chunk_{chunk_idx:03d}.npz"), mris, segs)
        chunk_idx += 1

    print(f"Wrote {chunk_idx} chunk file(s) to {args.output_dir}")
    for name, reason in skipped:
        print(f"  skipped {name}: {reason}")


if __name__ == "__main__":
    main()
