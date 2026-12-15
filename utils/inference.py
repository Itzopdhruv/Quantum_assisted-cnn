"""Gaussian-weighted sliding-window inference over full MRI volumes.

The model is trained on 128^3 patches. At test time the full
``240 x 240 x 155`` volume is covered by overlapping windows. Each window's
softmax output is weighted by a 3D Gaussian, which trusts the window centre
more than its borders. The weighted outputs are accumulated and normalised.
"""

from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data.preprocessing import to_brats_labels, zscore_normalize


def gaussian_importance_map(window_size: Sequence[int], sigma_scale: float = 0.5) -> torch.Tensor:
    """3D Gaussian centred in the window, with peak value 1.

    The standard deviation along each axis is ``sigma_scale * window_size``.
    """
    coords = [torch.arange(s, dtype=torch.float32) - (s - 1) / 2.0 for s in window_size]
    grids = torch.meshgrid(*coords, indexing="ij")
    exponent = sum((g / (sigma_scale * s)) ** 2 for g, s in zip(grids, window_size))
    gaussian = torch.exp(-0.5 * exponent)
    return gaussian / gaussian.max()


def window_starts(size: int, window: int, stride: int) -> List[int]:
    """Window start positions that cover ``[0, size)`` completely.

    The last window is aligned to the end of the axis, so no border voxels are
    left out when ``size - window`` is not a multiple of ``stride``.
    """
    if size <= window:
        return [0]
    starts = list(range(0, size - window + 1, stride))
    if starts[-1] != size - window:
        starts.append(size - window)
    return starts


@torch.no_grad()
def sliding_window_inference(
    inputs: torch.Tensor,
    model: torch.nn.Module,
    window_size: Tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.5,
    num_classes: int = 4,
    sigma_scale: float = 0.5,
    use_amp: bool = True,
) -> torch.Tensor:
    """Class probabilities for a full volume.

    Args:
        inputs: Normalised volume ``(B, C, H, W, D)`` on the model's device.
        overlap: Fraction of overlap between neighbouring windows, in ``[0, 1)``.

    Returns:
        Probability map ``(B, num_classes, H, W, D)`` (float32, on ``inputs.device``).
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")

    device = inputs.device
    _, _, h, w, d = inputs.shape

    # Pad volumes that are smaller than the window along any axis.
    pad = [max(0, ws - s) for ws, s in zip(window_size, (h, w, d))]
    if any(pad):
        inputs = F.pad(inputs, (0, pad[2], 0, pad[1], 0, pad[0]))
    b, _, hp, wp, dp = inputs.shape

    strides = [max(1, int(ws * (1.0 - overlap))) for ws in window_size]
    gaussian = gaussian_importance_map(window_size, sigma_scale).to(device)[None, None]

    prob_sum = torch.zeros((b, num_classes, hp, wp, dp), dtype=torch.float32, device=device)
    weight_sum = torch.zeros((1, 1, hp, wp, dp), dtype=torch.float32, device=device)
    amp_enabled = use_amp and device.type == "cuda"

    wx, wy, wz = window_size
    for x in window_starts(hp, wx, strides[0]):
        for y in window_starts(wp, wy, strides[1]):
            for z in window_starts(dp, wz, strides[2]):
                patch = inputs[:, :, x:x + wx, y:y + wy, z:z + wz]
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    logits = model(patch)
                probs = torch.softmax(logits.float(), dim=1)
                prob_sum[:, :, x:x + wx, y:y + wy, z:z + wz] += probs * gaussian
                weight_sum[:, :, x:x + wx, y:y + wy, z:z + wz] += gaussian

    probs = prob_sum / weight_sum.clamp_min(1e-8)
    return probs[:, :, :h, :w, :d]


@torch.no_grad()
def predict_volume(
    mri: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    mean: Sequence[float],
    std: Sequence[float],
    patch_size: int = 128,
    overlap: float = 0.75,
    num_classes: int = 4,
    use_amp: bool = True,
) -> np.ndarray:
    """Segment one raw, channels-first MRI volume ``(4, H, W, D)``.

    The volume is Z-score normalised exactly as in training, segmented with
    sliding-window inference, and returned as an ``(H, W, D)`` label map
    (``uint8``, values in ``{0, 1, 2, 4}``).
    """
    model.eval()
    x = torch.from_numpy(zscore_normalize(mri, mean, std))[None].to(device)
    probs = sliding_window_inference(
        x, model, window_size=(patch_size,) * 3, overlap=overlap, num_classes=num_classes, use_amp=use_amp
    )
    return to_brats_labels(probs.argmax(dim=1)[0].to(torch.uint8).cpu().numpy())
