"""Post-processing of predicted label maps."""

import numpy as np
from scipy import ndimage


def remove_small_components(pred: np.ndarray, min_size: int = 500) -> np.ndarray:
    """Remove connected tumour components smaller than ``min_size`` voxels.

    Components are taken over the binary tumour mask (all non-zero labels).
    Small, isolated false-positive specks are set to background. Larger
    components keep their predicted sub-region labels.
    """
    if min_size <= 0:
        return pred.copy()

    labeled, num_components = ndimage.label(pred > 0)
    if num_components == 0:
        return pred.copy()

    sizes = np.bincount(labeled.ravel())
    too_small = sizes < min_size
    too_small[0] = False  # index 0 is the background, never removed

    cleaned = pred.copy()
    cleaned[too_small[labeled]] = 0
    return cleaned
