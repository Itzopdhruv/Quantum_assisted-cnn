"""Train QA-CNN on preprocessed BraTS 2021 chunks.

Usage:
    python train.py --data_dir ./preprocessed_data --output_dir ./runs/qacnn
"""

import argparse
import gc
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from data import (
    BraTS3DChunkDataset,
    compute_intensity_stats,
    find_chunk_files,
    iter_subjects,
    list_subjects,
    split_subjects,
    to_channels_first,
)
from losses import CombinedLoss3D
from models import QACNN, count_parameters
from utils import get_device, load_checkpoint, save_checkpoint, seed_worker, set_seed, train_one_epoch, validate


def parse_args():
    p = argparse.ArgumentParser(description="Train the Quantum-Assisted CNN (QA-CNN) on BraTS 2021.")
    # Data
    p.add_argument("--data_dir", required=True, help="Folder with chunk_*.npz files.")
    p.add_argument("--output_dir", default="./runs/qacnn", help="Checkpoints and logs are written here.")
    p.add_argument("--val_ratio", type=float, default=0.1, help="Fraction of subjects used for validation.")
    p.add_argument("--test_ratio", type=float, default=0.1, help="Fraction of subjects held out for testing.")
    p.add_argument("--patch_size", type=int, default=128, help="Edge of the cubic training patch (multiple of 16).")
    p.add_argument("--stride", type=int, default=64, help="Stride of the sub-volume sliding window.")
    p.add_argument("--num_workers", type=int, default=2)
    # Optimisation
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--accumulation_steps", type=int, default=4, help="Effective batch = batch_size x this.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--lr_factor", type=float, default=0.5, help="ReduceLROnPlateau factor.")
    p.add_argument("--lr_patience", type=int, default=3, help="ReduceLROnPlateau patience (epochs).")
    p.add_argument("--early_stopping", type=int, default=3,
                   help="Stop after this many epochs without improvement (0 disables).")
    p.add_argument("--monitor", choices=["val_loss", "val_dice"], default="val_dice",
                   help="Metric used to select the best checkpoint.")
    # Loss
    p.add_argument("--alpha", type=float, default=0.5, help="Weight of the focal term in the combined loss.")
    p.add_argument("--gamma", type=float, default=2.0, help="Focal loss focusing parameter.")
    # Misc
    p.add_argument("--no_amp", action="store_true", help="Disable mixed precision on CUDA.")
    p.add_argument("--device", default="auto", help="auto (CUDA if available, else CPU) | cuda | cuda:0 | cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None, help="Path to a checkpoint (e.g. last.pt) to resume from.")
    return p.parse_args()


def build_loaders(args, stats=None):
    chunk_files = find_chunk_files(args.data_dir)
    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.npz files found in {args.data_dir}")
    train_subjects, val_subjects, test_subjects = split_subjects(
        list_subjects(chunk_files), args.val_ratio, args.test_ratio
    )
    if stats is None:
        stats = compute_intensity_stats(to_channels_first(mri) for _, mri, _ in iter_subjects(train_subjects))

    train_set = BraTS3DChunkDataset(train_subjects, *stats, args.patch_size, args.stride, is_train=True)
    val_set = BraTS3DChunkDataset(val_subjects, *stats, args.patch_size, args.stride, is_train=False)

    common = dict(
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **common)

    print(f"Subjects: {len(train_subjects)} train / {len(val_subjects)} val / {len(test_subjects)} test")
    print(f"Patches : {len(train_set)} train / {len(val_set)} val")
    return train_loader, val_loader, stats


def main():
    args = parse_args()
    if args.patch_size % 16 != 0:
        raise ValueError("--patch_size must be a multiple of 16 (four 2x down-sampling stages).")

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = get_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Device: {device} | mixed precision: {use_amp}")

    model = QACNN().to(device)
    params = count_parameters(model)
    print(f"Parameters: {params['total']:,} total ({params['quantum']} quantum)")

    criterion = CombinedLoss3D(alpha=args.alpha, gamma=args.gamma)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    config = vars(args).copy()
    history = {"train_loss": [], "train_dice": [], "val_loss": [], "val_dice": [], "lr": []}
    minimize = args.monitor == "val_loss"
    best_metric = float("inf") if minimize else float("-inf")
    start_epoch, epochs_without_improvement, stats = 0, 0, None

    if args.resume:
        ckpt = load_checkpoint(args.resume, model, device, optimizer, scheduler, scaler)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        best_metric = ckpt["best_metric"]
        stats = ckpt["config"]["intensity_mean"], ckpt["config"]["intensity_std"]
        scores = history[args.monitor]
        epochs_without_improvement = len(scores) - 1 - scores.index(min(scores) if minimize else max(scores))
        print(f"Resumed from {args.resume} at epoch {start_epoch + 1}")

    train_loader, val_loader, stats = build_loaders(args, stats)
    config["intensity_mean"], config["intensity_std"] = stats

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            accumulation_steps=args.accumulation_steps, grad_clip=args.grad_clip, use_amp=use_amp,
            desc=f"epoch {epoch + 1}/{args.epochs} [train]",
        )
        val_stats = validate(model, val_loader, criterion, device, use_amp=use_amp,
                             desc=f"epoch {epoch + 1}/{args.epochs} [val]")
        scheduler.step(val_stats["loss"])

        lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_stats["loss"])
        history["train_dice"].append(train_stats["dice"])
        history["val_loss"].append(val_stats["loss"])
        history["val_dice"].append(val_stats["dice"])
        history["lr"].append(lr)

        current = val_stats["loss"] if minimize else val_stats["dice"]
        improved = current < best_metric if minimize else current > best_metric
        if improved:
            best_metric = current
            epochs_without_improvement = 0
            save_checkpoint(os.path.join(args.output_dir, "best.pt"), model, epoch,
                            best_metric=best_metric, config=config, history=history)
        else:
            epochs_without_improvement += 1

        save_checkpoint(os.path.join(args.output_dir, "last.pt"), model, epoch, optimizer, scheduler, scaler,
                        best_metric=best_metric, config=config, history=history)
        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | "
            f"train loss {train_stats['loss']:.4f} dice {train_stats['dice']:.4f} | "
            f"val loss {val_stats['loss']:.4f} dice {val_stats['dice']:.4f} | "
            f"lr {lr:.2e} | {time.time() - t0:.0f}s" + ("  <- best" if improved else "")
        )

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if args.early_stopping and epochs_without_improvement >= args.early_stopping:
            print(f"Early stopping: no improvement in {args.monitor} for {args.early_stopping} epochs.")
            break

    print(f"Done. Best {args.monitor}: {best_metric:.4f}. Checkpoints in {args.output_dir}")


if __name__ == "__main__":
    main()
