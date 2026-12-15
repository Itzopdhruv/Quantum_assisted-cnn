"""Segmentation metrics: the batch Dice used during training and the BraTS region metrics.

The BraTS evaluation regions are built from the labels
``1 = NCR/NET`` (necrotic and non-enhancing core), ``2 = ED`` (peritumoral edema)
and ``4 = ET`` (enhancing tumour):

* **WT** (whole tumour)    = {1, 2, 4}
* **TC** (tumour core)     = {1, 4}
* **ET** (enhancing tumour) = {4}
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import ndimage

BRATS_REGIONS: Dict[str, Tuple[int, ...]] = {
    "WT": (1, 2, 4),
    "TC": (1, 4),
    "ET": (4,),
}


@torch.no_grad()
def batch_tumor_dice(logits: torch.Tensor, target: torch.Tensor, classes: Sequence[int] = (1, 2, 3)) -> float:
    """Mean hard Dice over the tumour classes present in prediction or target.

    A quick monitor used during training and validation. Classes absent from
    both the prediction and the target are skipped. Returns ``nan`` when no
    tumour class is present at all.
    """
    pred = logits.argmax(dim=1)
    scores = []
    for c in classes:
        p = pred == c
        t = target == c
        denominator = p.sum() + t.sum()
        if denominator > 0:
            scores.append((2.0 * (p & t).sum() / denominator).item())
    return float(np.mean(scores)) if scores else float("nan")


def region_mask(seg: np.ndarray, region: str) -> np.ndarray:
    """Boolean mask of a BraTS region (``"WT"``, ``"TC"`` or ``"ET"``)."""
    return np.isin(seg, BRATS_REGIONS[region])


def dice_score(pred: np.ndarray, target: np.ndarray, empty_value: float = 1.0) -> float:
    """Dice coefficient ``2|X & Y| / (|X| + |Y|)`` of two boolean masks.

    When both masks are empty, the prediction is correct and ``empty_value``
    is returned (1.0, the BraTS convention).
    """
    pred = pred.astype(bool, copy=False)
    target = target.astype(bool, copy=False)
    denominator = pred.sum() + target.sum()
    if denominator == 0:
        return float(empty_value)
    return float(2.0 * np.logical_and(pred, target).sum() / denominator)


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
    return mask & ~eroded


def hausdorff_95(
    pred: np.ndarray, target: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)
) -> float:
    """95th-percentile symmetric Hausdorff distance between two masks, in mm.

    Surface-to-surface distances in both directions are pooled and their 95th
    percentile is returned. Returns 0.0 when both masks are empty, and ``nan``
    when exactly one is empty (the distance is undefined).
    """
    pred = pred.astype(bool, copy=False)
    target = target.astype(bool, copy=False)
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return float("nan")

    # Work inside the bounding box of both masks (plus a 1-voxel margin) for speed.
    coords = np.argwhere(pred | target)
    lo = np.maximum(coords.min(axis=0) - 1, 0)
    hi = np.minimum(coords.max(axis=0) + 2, pred.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    pred, target = pred[box], target[box]

    pred_surface, target_surface = _surface(pred), _surface(target)
    dist_to_target = ndimage.distance_transform_edt(~target_surface, sampling=spacing)
    dist_to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)

    distances = np.concatenate([dist_to_target[pred_surface], dist_to_pred[target_surface]])
    return float(np.percentile(distances, 95))


def brats_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    compute_hd95: bool = True,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """Dice (and optionally HD95) for the WT, TC and ET regions of one case."""
    results: Dict[str, Optional[float]] = {}
    for region in BRATS_REGIONS:
        p, t = region_mask(pred, region), region_mask(target, region)
        results[f"dice_{region}"] = dice_score(p, t)
        if compute_hd95:
            results[f"hd95_{region}"] = hausdorff_95(p, t, spacing)
    return results


def summarize(case_metrics: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Mean, standard deviation and number of defined values for every metric."""
    if not case_metrics:
        return {}
    summary = {}
    for key in case_metrics[0]:
        values = np.array([m[key] for m in case_metrics], dtype=np.float64)
        valid = values[~np.isnan(values)]
        summary[key] = {
            "mean": float(valid.mean()) if valid.size else float("nan"),
            "std": float(valid.std()) if valid.size else float("nan"),
            "n": int(valid.size),
        }
    return summary
