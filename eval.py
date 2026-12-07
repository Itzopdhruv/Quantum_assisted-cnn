"""Evaluate a trained QA-CNN on full BraTS volumes.

Every case is Z-score normalised, segmented with Gaussian-weighted
sliding-window inference over the full volume, cleaned by removing small
connected components, and scored with Dice and HD95 on the BraTS regions
WT, TC and ET.

Usage:
    python eval.py --checkpoint ./runs/qacnn/best.pt --data_dir ./preprocessed_data
"""

import argparse
import csv
import json
import os

import torch
from tqdm import tqdm

from data import FLAIR_INDEX, count_volumes, find_chunk_files, iter_chunk_volumes, split_chunk_files, to_channels_first
from models import QACNN
from utils import brats_metrics, get_device, load_checkpoint, predict_volume, remove_small_components, summarize


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate QA-CNN with sliding-window inference.")
    p.add_argument("--checkpoint", required=True, help="best.pt from train.py, or a bare state_dict.")
    p.add_argument("--data_dir", required=True, help="Folder with chunk_*.npz files.")
    p.add_argument("--split", choices=["val", "all"], default="val",
                   help="'val' uses the same chunk-level hold-out as train.py.")
    p.add_argument("--val_split", type=float, default=0.2, help="Must match the value used for training.")
    p.add_argument("--patch_size", type=int, default=128)
    p.add_argument("--overlap", type=float, default=0.75, help="Sliding-window overlap in [0, 1).")
    p.add_argument("--min_component_size", type=int, default=500,
                   help="Remove tumour components smaller than this (voxels). 0 disables.")
    p.add_argument("--no_hd95", action="store_true", help="Skip the HD95 computation.")
    p.add_argument("--max_cases", type=int, default=None, help="Evaluate only the first N cases.")
    p.add_argument("--output_dir", default=None, help="Write per-case CSV, summary JSON and figures here.")
    p.add_argument("--save_figures", action="store_true", help="Save an overlay figure per case (needs --output_dir).")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)

    chunk_files = find_chunk_files(args.data_dir)
    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.npz files found in {args.data_dir}")
    if args.split == "val":
        _, chunk_files = split_chunk_files(chunk_files, args.val_split)

    total_cases = sum(count_volumes(f) for f in chunk_files)
    if args.max_cases is not None:
        total_cases = min(total_cases, args.max_cases)

    model = QACNN().to(device)
    load_checkpoint(args.checkpoint, model, device)
    model.eval()

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    if args.save_figures:
        if not args.output_dir:
            raise ValueError("--save_figures needs --output_dir")
        from utils.visualization import plot_segmentation

        os.makedirs(os.path.join(args.output_dir, "figures"), exist_ok=True)

    rows = []
    progress = tqdm(iter_chunk_volumes(chunk_files), total=total_cases, desc="Evaluating")
    for i, (case_id, mri, seg) in enumerate(progress):
        if i >= total_cases:
            break
        mri = to_channels_first(mri)
        pred = predict_volume(mri, model, device, patch_size=args.patch_size,
                              overlap=args.overlap, use_amp=not args.no_amp)
        pred = remove_small_components(pred, args.min_component_size)

        metrics = brats_metrics(pred, seg, compute_hd95=not args.no_hd95)
        rows.append({"case": case_id, **metrics})
        progress.set_postfix({k.replace("dice_", ""): f"{v:.3f}" for k, v in metrics.items() if k.startswith("dice")})

        if args.save_figures:
            name = case_id.replace("/", "_")
            plot_segmentation(mri[FLAIR_INDEX], pred, seg, title=case_id,
                              save_path=os.path.join(args.output_dir, "figures", f"{name}.png"), show=False)

    summary = summarize([{k: v for k, v in r.items() if k != "case"} for r in rows])
    print(f"\nEvaluated {len(rows)} case(s)")
    for key, stats in summary.items():
        print(f"  {key:<10} {stats['mean']:.4f} ± {stats['std']:.4f}  (n = {stats['n']})")

    if args.output_dir and rows:
        with open(os.path.join(args.output_dir, "per_case_metrics.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
            json.dump({"num_cases": len(rows), "metrics": summary, "settings": vars(args)}, f, indent=2)
        print(f"Saved metrics to {args.output_dir}")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    main()
