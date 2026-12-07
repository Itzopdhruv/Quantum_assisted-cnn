"""Sanity-check preprocessed chunks: shapes, modalities and label distribution.

Usage:
    python scripts/inspect_chunks.py --data_dir ./preprocessed_data [--num_cases 3]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.chunks import count_volumes, find_chunk_files, iter_chunk_volumes  # noqa: E402
from data.preprocessing import to_channels_first  # noqa: E402

LABEL_NAMES = {
    0: "Background",
    1: "Necrotic / non-enhancing tumour core (NCR/NET)",
    2: "Peritumoral edema (ED)",
    4: "Enhancing tumour (ET)",
}


def parse_args():
    p = argparse.ArgumentParser(description="Inspect BraTS chunk files.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--num_cases", type=int, default=1, help="Number of cases to describe in detail.")
    return p.parse_args()


def describe_case(case_id: str, mri: np.ndarray, seg: np.ndarray) -> bool:
    print(f"\n=== {case_id} ===")
    print(f"MRI shape (stored): {mri.shape}  dtype: {mri.dtype}")
    mri = to_channels_first(mri)
    for name, channel in zip(("T1", "T1ce", "T2", "FLAIR"), mri):
        brain = channel[channel > 0]
        stats = f"mean {brain.mean():9.2f}  std {brain.std():9.2f}" if brain.size else "empty"
        print(f"  {name:<5} brain voxels {brain.size:>9,}  {stats}")

    print(f"Segmentation shape: {seg.shape}  dtype: {seg.dtype}")
    labels, counts = np.unique(seg, return_counts=True)
    ok = True
    for label, count in zip(labels.tolist(), counts.tolist()):
        name = LABEL_NAMES.get(label, "UNEXPECTED LABEL")
        ok &= label in LABEL_NAMES
        print(f"  label {label}: {count:>10,} voxels ({100.0 * count / seg.size:6.3f}%)  {name}")
    return ok


def main():
    args = parse_args()
    chunk_files = find_chunk_files(args.data_dir)
    if not chunk_files:
        raise SystemExit(f"No chunk_*.npz files in {args.data_dir}")

    total = sum(count_volumes(f) for f in chunk_files)
    print(f"Found {len(chunk_files)} chunk file(s) holding {total} case(s).")

    all_ok = True
    for i, (case_id, mri, seg) in enumerate(iter_chunk_volumes(chunk_files)):
        if i >= args.num_cases:
            break
        all_ok &= describe_case(case_id, mri, seg)

    print("\nAll inspected labels are valid BraTS 2021 labels {0, 1, 2, 4}." if all_ok
          else "\nWARNING: unexpected labels found (BraTS 2021 uses {0, 1, 2, 4}).")


if __name__ == "__main__":
    main()
