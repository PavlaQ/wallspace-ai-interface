"""Creases between adjacent planes (knee wall + slope, room corners).

Contact between two planes is found in image space: dilate each plane's mask by
`reach` (>= touch_px, and >= 1% of the image diagonal so a segmentation-noise gap
of a few pixels doesn't hide a real crease) and require the dilated masks to
overlap. Two extra checks reject a spurious overlap between unrelated planes:
the overlap must actually straddle the projected 3D intersection line (median
perpendicular distance to that line < 2*reach), and its length along the line
must cover a large fraction (`min_shared`) of the smaller plane's own extent
measured along that same direction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planes import Plane
from polygon import homography_plane_to_image, rectify_points


@dataclass
class Fold:
    a: int
    b: int
    edge_px: np.ndarray
    side_a: str
    side_b: str


def _dilate(m: np.ndarray, px: int) -> np.ndarray:
    d = m.copy()
    for _ in range(px):
        d[1:] |= d[:-1]; d[:-1] |= d[1:]; d[:, 1:] |= d[:, :-1]; d[:, :-1] |= d[:, 1:]
    return d


def _intersection_line_3d(a: Plane, b: Plane) -> tuple[np.ndarray, np.ndarray] | None:
    d = np.cross(a.normal.astype(np.float64), b.normal.astype(np.float64))
    if np.linalg.norm(d) < 1e-6:
        return None
    d /= np.linalg.norm(d)
    # Point on both planes: solve [na; nb; d] p = [-da; -db; 0]
    A = np.stack([a.normal, b.normal, d])
    p = np.linalg.solve(A, np.array([-a.d, -b.d, 0.0]))
    return p, d


def _project_line(K: np.ndarray, p0: np.ndarray, d: np.ndarray) -> np.ndarray | None:
    """Project a short, symmetric baseline around p0 (along d) into the image.

    A symmetric baseline (rather than p0 -> p0+d) keeps both sample points close
    to p0 so one of them isn't spuriously behind the camera when the other is in
    front. Returns None (skip this pair) when either sample has non-positive
    depth, instead of dividing by a non-positive z and raising a RuntimeWarning.
    """
    P = np.stack([p0 - 0.05 * d, p0 + 0.05 * d])
    if np.any(P[:, 2] <= 0):
        return None
    q = P @ K.T
    return q[:, :2] / q[:, 2:3]


def _extent_along(mask: np.ndarray, origin_px: np.ndarray, dir_px: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:                           # empty mask: no extent, and t.max() would raise
        return 0.0
    pts = np.stack([xs + 0.5, ys + 0.5], axis=1)
    t = (pts - origin_px) @ dir_px
    return float(t.max() - t.min())


def _side_of_quad(plane: Plane, K: np.ndarray, quad_px: np.ndarray, edge_px: np.ndarray) -> str:
    """Which side of THIS plane's own rectified rectangle the crease lies on.

    The client attaches the neighbouring plane on the returned side, so the answer
    must name a side PARALLEL to the crease. Picking the nearest of all four sides
    (the previous heuristic) fails exactly when the crease falls inside the
    rectangle -- normal on real photos, where segmentation noise pushes a mask a few
    pixels past the corner -- because a perpendicular side can then be the closest
    one. So: take the axis from the crease direction in the plane frame first, then
    the nearer of the two ends along the other axis.
    """
    Hm = homography_plane_to_image(plane, K)
    q = rectify_points(quad_px, Hm)
    e = rectify_points(edge_px, Hm)
    x0, y0 = q.min(axis=0)
    x1, y1 = q.max(axis=0)
    m = e.mean(axis=0)
    d = e[1] - e[0]
    if abs(d[1]) >= abs(d[0]):                 # crease runs vertically in the plane frame
        return "left" if abs(m[0] - x0) <= abs(m[0] - x1) else "right"
    return "top" if abs(m[1] - y0) <= abs(m[1] - y1) else "bottom"


def find_folds(planes: list[Plane], K: np.ndarray, quads_px: dict[int, np.ndarray], *,
               min_shared: float = 0.6, touch_px: int = 4, angle_range=(15.0, 165.0)) -> list[Fold]:
    if not planes:
        return []
    H, W = planes[0].pixels.shape
    reach = max(touch_px, int(np.ceil(0.01 * np.hypot(W, H))))
    dilated = {p.id: _dilate(p.pixels, reach) for p in planes}

    out: list[Fold] = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            a, b = planes[i], planes[j]
            ang = np.degrees(np.arccos(np.clip(np.dot(a.normal, b.normal), -1, 1)))
            if not (angle_range[0] <= ang <= angle_range[1]):
                continue
            line = _intersection_line_3d(a, b)
            if line is None:
                continue
            p0, d = line
            e2 = _project_line(K, p0, d)
            if e2 is None:
                continue
            dir_px = e2[1] - e2[0]
            n = np.linalg.norm(dir_px)
            if n < 1e-9:
                continue
            dir_px = dir_px / n
            nrm_px = np.array([-dir_px[1], dir_px[0]])

            contact = dilated[a.id] & dilated[b.id]
            if not contact.any():
                continue
            ys, xs = np.nonzero(contact)
            pts_px = np.stack([xs + 0.5, ys + 0.5], axis=1)

            perp = (pts_px - e2[0]) @ nrm_px
            if np.median(np.abs(perp)) >= 2 * reach:
                continue

            t = (pts_px - e2[0]) @ dir_px
            length_px = float(t.max() - t.min())
            shorter_extent = min(_extent_along(a.pixels, e2[0], dir_px), _extent_along(b.pixels, e2[0], dir_px))
            if shorter_extent <= 0 or length_px < min_shared * shorter_extent:
                continue

            edge_px = np.stack([e2[0] + dir_px * t.min(), e2[0] + dir_px * t.max()])
            out.append(Fold(a.id, b.id, edge_px,
                            _side_of_quad(a, K, quads_px[a.id], edge_px),
                            _side_of_quad(b, K, quads_px[b.id], edge_px)))
    return out
