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
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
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
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Dict[str, Any]:
    """Load a checkpoint into ``model`` (and, optionally, the training state).

    Returns:
        The checkpoint dictionary written by :func:`save_checkpoint`.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(_clean_state_dict(checkpoint["model_state_dict"]))

    if optimizer is not None and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint
