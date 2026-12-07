"""Analytic room scenes for testing geometry code without a neural model.

Camera at origin, looks down +Z, +X right, +Y down (image convention).
Each plane is a 3D rectangle; we ray-cast every pixel, keep the nearest hit.
Normals are oriented toward the camera: for a point p on the plane, n·p < 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SynthPlane:
    id: int
    corners: np.ndarray            # (4,3) TL, TR, BR, BL in 3D (metres)
    color: tuple[int, int, int]

    @property
    def normal(self) -> np.ndarray:
        a, b, d = self.corners[0], self.corners[1], self.corners[3]
        n = np.cross(b - a, d - a)
        n /= np.linalg.norm(n)
        # Orient toward the camera (origin).
        return -n if np.dot(n, a) > 0 else n

    @property
    def width_m(self) -> float:
        return float(np.linalg.norm(self.corners[1] - self.corners[0]))

    @property
    def height_m(self) -> float:
        return float(np.linalg.norm(self.corners[3] - self.corners[0]))


@dataclass
class Scene:
    points: np.ndarray
    normals: np.ndarray
    labels: np.ndarray
    rgb: np.ndarray
    planes: list[SynthPlane]
    fov_deg: float
    occluders: list[SynthPlane] = field(default_factory=list)


def focal_px(fov_deg: float, width_px: int) -> float:
    return (width_px / 2) / np.tan(np.radians(fov_deg) / 2)


def _rot_y(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rect(center: np.ndarray, right: np.ndarray, down: np.ndarray, w: float, h: float) -> np.ndarray:
    right = right / np.linalg.norm(right)
    down = down / np.linalg.norm(down)
    tl = center - right * w / 2 - down * h / 2
    return np.stack([tl, tl + right * w, tl + right * w + down * h, tl + down * h])


def render(planes: list[SynthPlane], size: tuple[int, int], fov_deg: float = 70.0,
           occluders: list[SynthPlane] | None = None) -> Scene:
    W, H = size
    f = focal_px(fov_deg, W)
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dirs = np.stack([(us - W / 2) / f, (vs - H / 2) / f, np.ones_like(us)], axis=-1)  # (H,W,3)

    depth = np.full((H, W), np.inf)
    points = np.zeros((H, W, 3), np.float32)
    normals = np.zeros((H, W, 3), np.float32)
    labels = np.zeros((H, W), np.uint8)
    rgb = np.full((H, W, 3), 40, np.uint8)

    for label, pl in [(p.id, p) for p in planes] + [(0, o) for o in (occluders or [])]:
        n = pl.normal
        a = pl.corners[0]
        denom = dirs @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (a @ n) / denom
        hit = (t > 0) & np.isfinite(t)
        p = dirs * t[..., None]
        # Inside test via rectangle basis.
        right = pl.corners[1] - a
        down = pl.corners[3] - a
        rel = p - a
        u = (rel @ right) / (right @ right)
        v = (rel @ down) / (down @ down)
        inside = hit & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (t < depth)
        depth[inside] = t[inside]
        points[inside] = p[inside]
        normals[inside] = n
        labels[inside] = label
        rgb[inside] = pl.color

    return Scene(points, normals, labels, rgb, planes, fov_deg, list(occluders or []))


def single_wall(angle_deg: float, width_m: float, height_m: float, size=(160, 120),
                distance_m: float = 3.0, fov_deg: float = 70.0) -> Scene:
    R = _rot_y(angle_deg)
    center = R @ np.array([0.0, 0.0, distance_m])
    right = R @ np.array([1.0, 0.0, 0.0])
    down = np.array([0.0, 1.0, 0.0])
    wall = SynthPlane(1, _rect(center, right, down, width_m, height_m), (200, 195, 185))
    return render([wall], size, fov_deg)


def knee_wall_with_slope(size=(160, 120), knee_h: float = 1.0, slope_len: float = 1.8,
                         slope_deg: float = 45.0, width_m: float = 3.2, distance_m: float = 3.0) -> Scene:
    # Knee wall: vertical, bottom of frame. Slope: leans away from camera above it.
    knee_center = np.array([0.0, 0.8 - knee_h / 2, distance_m])
    knee = SynthPlane(1, _rect(knee_center, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), width_m, knee_h), (200, 195, 185))
    top_edge_y = 0.8 - knee_h
    s = np.radians(slope_deg)
    slope_dir = np.array([0.0, -np.cos(s), np.sin(s)])  # up and away
    slope_center = np.array([0.0, top_edge_y, distance_m]) + slope_dir * slope_len / 2
    slope = SynthPlane(2, _rect(slope_center, np.array([1.0, 0, 0]), -slope_dir, width_m, slope_len), (190, 186, 178))
    return render([knee, slope], size)


def corner(size=(160, 120), distance_m: float = 3.0, height_m: float = 2.6) -> Scene:
    # Two walls meeting at 90°, sharing the vertical edge at (0.2, ., distance_m):
    # the frontal wall spans x in [-2.2, 0.2], the side wall z in [distance_m-2,
    # distance_m]. They must actually touch or find_folds reports no crease.
    left = SynthPlane(1, _rect(np.array([-1.0, 0, distance_m]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 2.4, height_m), (200, 195, 185))
    right = SynthPlane(2, _rect(np.array([0.2, 0, distance_m - 1.0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), 2.0, height_m), (190, 186, 178))
    return render([left, right], size)


def wall_with_occluder(size=(160, 120)) -> Scene:
    base = single_wall(0, 3.2, 2.6, size)
    sofa = SynthPlane(9, _rect(np.array([0.0, 0.7, 2.4]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.6, 0.8), (90, 70, 60))
    return render(base.planes, size, base.fov_deg, occluders=[sofa])
