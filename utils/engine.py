"""Training and validation loops used by ``train.py``."""

from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import batch_tumor_dice


def _mean_dice(scores: List[float]) -> float:
    """Mean over the batches that contain tumour."""
    return float(np.nanmean(scores)) if np.isfinite(scores).any() else 0.0


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    accumulation_steps: int = 4,
    grad_clip: float = 1.0,
    use_amp: bool = True,
    desc: str = "train",
) -> Dict[str, float]:
    """One pass over ``loader`` with mixed precision and gradient accumulation.

    Gradients from ``accumulation_steps`` consecutive batches are summed before
    each optimiser step. With batch size 1 and 4 steps this behaves like a
    batch of 4 while keeping the memory footprint of a single 128^3 patch.
    Gradients are clipped to ``grad_clip`` (L2 norm) before every step.
    """
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    total_loss, dice_scores, num_batches = 0.0, [], len(loader)

    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(loader, desc=desc, leave=False)
    for step, (mri, seg) in enumerate(progress, start=1):
        mri = mri.to(device, non_blocking=True)
        seg = seg.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(mri)
        loss = criterion(logits, seg)
        scaler.scale(loss / accumulation_steps).backward()

        if step % accumulation_steps == 0 or step == num_batches:
            scaler.unscale_(optimizer)
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_loss = loss.item()
        batch_dice = batch_tumor_dice(logits.detach(), seg)
        total_loss += batch_loss
        dice_scores.append(batch_dice)
        progress.set_postfix(loss=f"{batch_loss:.4f}", dice=f"{batch_dice:.4f}")

    return {"loss": total_loss / max(num_batches, 1), "dice": _mean_dice(dice_scores)}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool = True,
    desc: str = "val",
) -> Dict[str, float]:
    """Patch-level validation loss and tumour Dice."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    total_loss, dice_scores, num_batches = 0.0, [], len(loader)

    progress = tqdm(loader, desc=desc, leave=False)
    for mri, seg in progress:
        mri = mri.to(device, non_blocking=True)
        seg = seg.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(mri)
        loss = criterion(logits, seg)

        batch_loss = loss.item()
        batch_dice = batch_tumor_dice(logits, seg)
        total_loss += batch_loss
        dice_scores.append(batch_dice)
        progress.set_postfix(loss=f"{batch_loss:.4f}", dice=f"{batch_dice:.4f}")

    return {"loss": total_loss / max(num_batches, 1), "dice": _mean_dice(dice_scores)}
