"""Saving and loading QA-CNN checkpoints."""

import os
from typing import Any, Dict, Optional

import torch


def _clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip the prefixes added by ``torch.compile`` and ``nn.DataParallel``."""
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    epoch: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    best_metric: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
    history: Optional[Dict[str, list]] = None,
) -> None:
    """Save the model weights plus everything needed to resume training."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": _clean_state_dict(model.state_dict()),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "best_metric": best_metric,
            "config": config or {},
            "history": history or {},
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a checkpoint into ``model`` (and, optionally, the training state).

    Accepts both the full checkpoints written by :func:`save_checkpoint` and a
    bare ``state_dict`` saved with ``torch.save(model.state_dict(), path)``.

    Returns:
        The checkpoint dictionary (for a bare ``state_dict``, a dictionary with
        ``epoch = -1``).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not (isinstance(checkpoint, dict) and "model_state_dict" in checkpoint):
        checkpoint = {"model_state_dict": checkpoint, "epoch": -1}

    model.load_state_dict(_clean_state_dict(checkpoint["model_state_dict"]), strict=strict)

    if optimizer is not None and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint
