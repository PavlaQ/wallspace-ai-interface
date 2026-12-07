"""Physical size of a plane's quad and of the room, with a confidence score."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planes import Plane
from polygon import homography_plane_to_image, rectify_points


@dataclass
class Measurement:
    width_cm: float
    height_cm: float
    confidence: float


def visible_ratio(quad_px: np.ndarray, W: int, H: int) -> float:
    """Fraction of the quad's area inside the image (sampled)."""
    n = 40
    s = np.linspace(0, 1, n)
    u, v = np.meshgrid(s, s)
    tl, tr, br, bl = quad_px
    pts = (tl[None, None] * (1 - u)[..., None] * (1 - v)[..., None] + tr[None, None] * u[..., None] * (1 - v)[..., None]
           + br[None, None] * u[..., None] * v[..., None] + bl[None, None] * (1 - u)[..., None] * v[..., None])
    inside = (pts[..., 0] >= 0) & (pts[..., 0] <= W) & (pts[..., 1] >= 0) & (pts[..., 1] <= H)
    return float(inside.mean())


def measure_quad(plane: Plane, quad_px: np.ndarray, K: np.ndarray, metric: bool) -> Measurement | None:
    if not metric:
        return None
    Hm = homography_plane_to_image(plane, K)
    q = rectify_points(quad_px, Hm)        # metres in plane frame
    w = float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)
    h = float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)
    H_img, W_img = plane.pixels.shape
    vis = visible_ratio(quad_px, W_img, H_img)
    depth = abs(plane.d)
    fit_q = 1.0 - min(1.0, plane.residual_rms / max(0.02 * depth, 1e-6))
    conf = 0.5 * vis + 0.4 * fit_q + 0.1 * min(1.0, plane.area_ratio / 0.2)
    return Measurement(round(w * 100, 1), round(h * 100, 1), float(np.clip(conf, 0, 1)))


def room_height_cm(planes: list[Plane], K: np.ndarray, kinds: dict[int, str]) -> tuple[float | None, float]:
    floors = [p for p in planes if kinds.get(p.id) == "floor"]
    ceils = [p for p in planes if kinds.get(p.id) == "ceiling"]
    if not floors or not ceils:
        return None, 0.0
    f = max(floors, key=lambda p: p.area_ratio)
    c = max(ceils, key=lambda p: p.area_ratio)
    # Gap along the floor's own normal, not the world vertical: orientation-invariant,
    # so a fit that isn't exactly (0, +-1, 0) doesn't under-read by cos(tilt).
    parallel = float(np.dot(f.normal, c.normal))
    h = abs(float(f.d) - float(c.d) * parallel)
    conf = 0.6 * abs(parallel) + 0.4 * min(1.0, (f.area_ratio + c.area_ratio) / 0.2)
    return float(round(h * 100, 1)), float(np.clip(conf, 0, 1))
