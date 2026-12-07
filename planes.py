"""Group wall-candidate pixels into 3D planes (sequential RANSAC on the point map)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Plane:
    id: int
    normal: np.ndarray
    d: float
    pixels: np.ndarray
    area_ratio: float
    residual_rms: float


HYPOTHESES = 60            # RANSAC seeds per plane
REFITS = 2                 # inlier re-selection rounds per plane; 3+ lets a plane drift across two walls 5 deg apart (test_planes)
COS_SEED =np.float32(np.cos(np.radians(20)))


def _fit_plane_lsq(P: np.ndarray) -> tuple[np.ndarray, float]:
    c = P.mean(axis=0)
    Q = P - c
    # Smallest eigenvector of the 3×3 scatter matrix == last right-singular vector of
    # Q, at a fraction of the cost of an SVD over every point.
    _, vecs = np.linalg.eigh(Q.T @ Q)
    n = vecs[:, 0]
    if np.dot(n, c) > 0:
        n = -n
    return n, float(-np.dot(n, c))


def fit_planes(points: np.ndarray, normals: np.ndarray, candidate_mask: np.ndarray, *,
               max_planes: int = 6, min_area: float = 0.015, dist_tol_ratio: float = 0.02,
               seed: int = 0) -> list[Plane]:
    H, W = candidate_mask.shape
    total = H * W
    remaining = candidate_mask.copy() & np.isfinite(points).all(axis=-1) & (points[..., 2] > 1e-3)
    rng = np.random.default_rng(seed)
    out: list[Plane] = []
    z_med = float(np.median(points[..., 2][remaining])) if remaining.any() else 1.0
    tol = dist_tol_ratio * z_med
    next_id = 1

    while len(out) < max_planes and remaining.sum() >= min_area * total:
        ys, xs = np.nonzero(remaining)
        P = points[ys, xs].astype(np.float64)
        N = normals[ys, xs].astype(np.float64)
        # Scoring runs in float32 (the model's own precision): the 60 hypothesis
        # evaluations are memory-bound matvecs over every remaining point, and
        # halving the bytes moved is the whole speed-up. The winner's refit stays
        # in float64 below.
        P32, N32 = points[ys, xs], normals[ys, xs]
        best_inl = None
        best_count = 0
        for _ in range(HYPOTHESES):
            i = rng.integers(len(P))
            # Seed from a local patch: pixel + its stored normal is a plane hypothesis.
            n = N32[i]
            if np.linalg.norm(n) < 0.5:
                continue
            d = -np.dot(n, P32[i])
            dist = np.abs(P32 @ n + d)
            ang_ok = (N32 @ n) > COS_SEED
            inl = (dist < tol) & ang_ok
            cnt = int(inl.sum())
            if cnt > best_count:
                best_count, best_inl = cnt, inl
        if best_inl is None or best_count < min_area * total:
            break
        n, d = _fit_plane_lsq(P[best_inl])
        # Re-select inliers against the refitted plane until the set stops growing. A single
        # pass left wall patches out for good: outside the seed fit's band, well inside the
        # final plane's (0.5 tol, 2 deg), too small to become a plane of their own -- a bare
        # "stain" in the middle of the wallpaper.
        inl = best_inl
        for _ in range(REFITS):
            grown = (np.abs(P @ n + d) < tol) & ((N @ n) > np.cos(np.radians(25)))
            if grown.sum() <= inl.sum() and inl is not best_inl:
                break
            inl = grown
            if inl.sum() < min_area * total:
                break
            n, d = _fit_plane_lsq(P[inl])
        if inl.sum() < min_area * total:
            break
        pix = np.zeros((H, W), bool)
        pix[ys[inl], xs[inl]] = True
        rms = float(np.sqrt(np.mean((P[inl] @ n + d) ** 2)))
        out.append(Plane(next_id, n.astype(np.float32), d, pix, float(pix.sum() / total), rms))
        next_id += 1
        remaining[pix] = False

    out.sort(key=lambda p: -p.area_ratio)
    for i, p in enumerate(out, start=1):
        p.id = i
    return out


def _cross_inlier_ratio(host: Plane, other: Plane, points: np.ndarray, tol: float) -> float:
    """Fraction of `other`'s pixels whose 3D point lies within `tol` of `host`'s plane."""
    ys, xs = np.nonzero(other.pixels)
    if len(xs) == 0:
        return 0.0
    P = points[ys, xs].astype(np.float64)
    ok = np.isfinite(P).all(axis=-1)
    if not ok.any():
        return 0.0
    dist = np.abs(P[ok] @ host.normal.astype(np.float64) + float(host.d))
    return float((dist < tol).mean())


def merge_similar(planes: list[Plane], points: np.ndarray | None = None, *, angle_deg: float = 8.0,
                  cross_inlier: float = 0.8, dist_tol_ratio: float = 0.02, touch_px: int = 3) -> list[Plane]:
    """Merge planes that are really one surface (e.g. a wall split by an occluder).

    Normals must agree within `angle_deg`. For the offset test, the `d` comparison the
    reference used is scale-relative and far too permissive on real photos: two planes
    a couple of degrees apart pass it, so one wall ends up split into overlapping
    near-parallel slivers. When the geometry `points` map is passed we instead require
    a real overlap in 3D -- at least `cross_inlier` of the smaller plane's pixels must
    lie within `tol` (= `dist_tol_ratio` x median depth) of the larger plane -- which
    merges duplicates of one surface while keeping two parallel walls 10 cm apart
    separate. Without `points` (legacy callers/tests) the old `d` test still applies.
    Touching in the image is never required: a sofa can fully separate one wall in two.

    `touch_px` is reserved (unused): merging is by geometry only.
    """
    planes = [Plane(p.id, p.normal.copy(), p.d, p.pixels.copy(), p.area_ratio, p.residual_rms) for p in planes]
    tol = None
    if points is not None and planes:
        any_pix = np.zeros_like(planes[0].pixels)
        for p in planes:
            any_pix |= p.pixels
        z = points[..., 2][any_pix & np.isfinite(points).all(axis=-1)]
        tol = dist_tol_ratio * (float(np.median(z)) if z.size else 1.0)
    merged = True
    while merged:
        merged = False
        for i in range(len(planes)):
            for j in range(i + 1, len(planes)):
                a, b = planes[i], planes[j]
                ang = np.degrees(np.arccos(np.clip(np.dot(a.normal, b.normal), -1, 1)))
                if ang > angle_deg:
                    continue
                if tol is not None:
                    # `a` is the larger plane (the list stays area-sorted), so ask how
                    # much of `b` sits on `a` -- the asymmetric test that catches a
                    # spurious sliver carved out of a real wall.
                    if _cross_inlier_ratio(a, b, points, tol) < cross_inlier:
                        continue
                elif abs(a.d - b.d) > 0.03 * max(abs(a.d), abs(b.d), 1e-3):
                    continue
                pix = a.pixels | b.pixels
                wa, wb = a.pixels.sum(), b.pixels.sum()
                n = (a.normal * wa + b.normal * wb)
                n /= np.linalg.norm(n)
                d = (a.d * wa + b.d * wb) / (wa + wb)
                planes[i] = Plane(a.id, n.astype(np.float32), float(d), pix, float(pix.mean()),
                                  max(a.residual_rms, b.residual_rms))
                del planes[j]
                merged = True
                break
            if merged:
                break
    planes.sort(key=lambda p: -p.area_ratio)
    for k, p in enumerate(planes, start=1):
        p.id = k
    return planes


def classify_kind(plane: Plane) -> str:
    """Angle between the normal and the vertical axis (+Y down) decides the kind."""
    tilt = np.degrees(np.arccos(min(1.0, abs(float(plane.normal[1])))))  # 90 = vertical surface
    if tilt > 75:
        return "wall"
    if tilt > 15:
        return "slope"
    return "ceiling" if plane.normal[1] > 0 else "floor"
