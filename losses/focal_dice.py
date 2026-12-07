"""Combined Focal + Dice loss for multi-class 3D segmentation.

``L_total = alpha * L_Focal + (1 - alpha) * L_Dice``

* ``L_Focal = -(1 - p_t)^gamma * log(p_t)``, averaged over all voxels. It down-weights
  the easy background voxels that make up about 99% of a BraTS volume.
* ``L_Dice`` is the soft Dice loss averaged over the active classes
  ``{0, 1, 2, 4}``. Channel 3 is never a BraTS label, so it is skipped.
"""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss3D(nn.Module):
    """Multi-class focal loss computed from logits."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits.float(), target, reduction="none")
        p_t = torch.exp(-ce)
        return ((1.0 - p_t) ** self.gamma * ce).mean()


class SoftDiceLoss3D(nn.Module):
    """Soft Dice loss averaged over ``classes`` (and over the batch)."""

    def __init__(self, classes: Sequence[int] = (0, 1, 2, 4), smooth: float = 1e-5):
        super().__init__()
        self.classes = tuple(classes)
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=1)
        spatial_dims = tuple(range(1, target.ndim))

        loss = logits.new_zeros((), dtype=torch.float32)
        for c in self.classes:
            p_c = probs[:, c]
            t_c = (target == c).float()
            intersection = (p_c * t_c).sum(dim=spatial_dims)
            denominator = p_c.sum(dim=spatial_dims) + t_c.sum(dim=spatial_dims)
            dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
            loss = loss + (1.0 - dice.mean())
        return loss / len(self.classes)


class CombinedLoss3D(nn.Module):
    """``alpha * Focal + (1 - alpha) * Dice``. Both terms are computed in float32."""

    def __init__(self, alpha: float = 0.5, gamma: float = 2.0, dice_classes: Sequence[int] = (0, 1, 2, 4)):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.focal = FocalLoss3D(gamma=gamma)
        self.dice = SoftDiceLoss3D(classes=dice_classes)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.focal(logits, target) + (1.0 - self.alpha) * self.dice(logits, target)
