"""Plotting helpers for MRI slices and segmentation overlays."""

from typing import Optional

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Colour per label value: 0 background, 1 NCR/NET, 2 edema, 3 unused, 4 enhancing.
LABEL_COLORS = ["black", "red", "green", "black", "yellow"]
LABEL_NAMES = {1: "NCR/NET (1)", 2: "Edema (2)", 4: "Enhancing tumour (4)"}
_CMAP = mcolors.ListedColormap(LABEL_COLORS)
_NORM = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], _CMAP.N)


def best_axial_slice(seg: np.ndarray) -> int:
    """Axial index (last axis) with the most tumour voxels, or the middle slice if there is no tumour."""
    tumour_per_slice = (seg > 0).sum(axis=(0, 1))
    if tumour_per_slice.max() == 0:
        return seg.shape[-1] // 2
    return int(tumour_per_slice.argmax())


def _overlay(ax, image: np.ndarray, labels: Optional[np.ndarray], title: str, alpha: float = 0.6):
    ax.imshow(np.rot90(image), cmap="gray")
    if labels is not None:
        masked = np.ma.masked_where(labels == 0, labels)
        ax.imshow(np.rot90(masked), cmap=_CMAP, norm=_NORM, alpha=alpha, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def plot_segmentation(
    flair: np.ndarray,
    prediction: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    slice_index: Optional[int] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """Plot an axial slice: FLAIR, ground-truth overlay (if given) and prediction overlay.

    Args:
        flair: FLAIR volume ``(H, W, D)`` (raw intensities look most natural).
        prediction: Predicted label map ``(H, W, D)``.
        ground_truth: Optional reference label map ``(H, W, D)``.
        slice_index: Axial slice to show. By default, the slice with the most
            tumour in ``ground_truth`` (or in ``prediction``).
    """
    if slice_index is None:
        slice_index = best_axial_slice(ground_truth if ground_truth is not None else prediction)

    panels = [("MRI (FLAIR)", None)]
    if ground_truth is not None:
        panels.append(("Ground truth", ground_truth))
    panels.append(("QA-CNN prediction", prediction))

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6))
    for ax, (panel_title, labels) in zip(np.atleast_1d(axes), panels):
        _overlay(ax, flair[:, :, slice_index], None if labels is None else labels[:, :, slice_index], panel_title)

    handles = [mpatches.Patch(color=LABEL_COLORS[k], label=v) for k, v in LABEL_NAMES.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle(title or f"Axial slice z = {slice_index}", fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
