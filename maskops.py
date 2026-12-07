"""Binary-mask morphology (numpy only, separable, 4-neighbourhood square window)."""
from __future__ import annotations

import numpy as np


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for ax in (0, 1):
        acc = out.copy()
        for d in range(1, r + 1):
            acc &= np.roll(out, d, axis=ax) & np.roll(out, -d, axis=ax)
        out = acc
    # np.roll wraps around; pixels within r of the border cannot be fully supported.
    out[:r, :] = False; out[-r:, :] = False; out[:, :r] = False; out[:, -r:] = False
    return out


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for ax in (0, 1):
        acc = out.copy()
        for d in range(1, r + 1):
            acc |= np.roll(out, d, axis=ax) | np.roll(out, -d, axis=ax)
        out = acc
    return out


def open_mask(mask: np.ndarray, r: int) -> np.ndarray:
    """Morphological opening (erode then dilate), intersected with the input so nothing is
    added. Removes protrusions thinner than 2·r px — the misclassified streaks along a sofa
    back or a skirting board that RANSAC drags into a wall plane and that otherwise stretch
    the plane's convex hull (and therefore its quad and cm size) far beyond the wall."""
    if r <= 0 or not mask.any():
        return mask.copy()
    return _dilate(_erode(mask, r), r) & mask
