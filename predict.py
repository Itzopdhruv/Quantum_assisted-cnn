"""Segment a raw BraTS case (NIfTI) and save the prediction as NIfTI.

Usage:
    python predict.py --checkpoint ./runs/qacnn/best.pt \
                      --case_dir /path/to/BraTS2021_00000 \
                      --output ./predictions/BraTS2021_00000_pred.nii.gz
"""

import argparse
import os

import torch

from data.nifti import load_brats_case, save_segmentation
from models import QACNN
from utils import brats_metrics, get_device, load_checkpoint, predict_volume, remove_small_components, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Run QA-CNN on one BraTS case.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--case_dir", required=True, help="Folder with *_t1, *_t1ce, *_t2, *_flair NIfTI files.")
    p.add_argument("--output", default=None, help="Output .nii.gz (default: <case>_pred.nii.gz in the case folder).")
    p.add_argument("--patch_size", type=int, default=128)
    p.add_argument("--overlap", type=float, default=0.75)
    p.add_argument("--min_component_size", type=int, default=500)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    model = QACNN().to(device)
    config = load_checkpoint(args.checkpoint, model, device)["config"]
    model.eval()

    mri, seg, reference = load_brats_case(args.case_dir, load_seg=True)
    pred = predict_volume(mri, model, device, config["intensity_mean"], config["intensity_std"],
                          patch_size=args.patch_size, overlap=args.overlap, use_amp=not args.no_amp)
    pred = remove_small_components(pred, args.min_component_size)

    case_name = os.path.basename(os.path.normpath(args.case_dir))
    output = args.output or os.path.join(args.case_dir, f"{case_name}_pred.nii.gz")
    save_segmentation(pred, reference, output)
    print(f"Saved segmentation to {output}")

    if seg is not None:
        spacing = tuple(float(s) for s in reference.header.get_zooms()[:3])
        for key, value in brats_metrics(pred, seg, spacing=spacing).items():
            print(f"  {key:<10} {value:.4f}")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    main()
