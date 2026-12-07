"""Straight-edged outline of a wall plane.

Walls are polygons with straight edges in 3D. The segmentation mask is jagged, so we
(1) take the convex hull of its pixel centres, (2) simplify, (3) fit lines to long
runs, (4) snap those lines to real image gradients, (5) straighten near-horizontal/
vertical lines in the rectified (fronto-parallel) view, (6) rebuild the polygon from
line intersections. The returned outer polygon is the convex hull of the plane's
mask: concave notches from foreground occluders are handled by the label mask, not
the polygon, and `planes.merge_similar` can produce a mask with disconnected same-
plane components (an occluded wall split in two), which only a hull-of-all-pixels
approach (rather than tracing a single connected component's boundary) covers
correctly.
"""
from __future__ import annotations

import numpy as np

from planes import Plane

# |sin| of the angle below which two consecutive fitted edge lines count as one edge.
PARALLEL_SIN = float(np.sin(np.radians(8.0)))


def camera_matrix(fov_deg: float, W: int, H: int) -> np.ndarray:
    f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64)


def plane_basis(plane: Plane, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Origin on the plane, u = image-right, v = image-down.

    Both flips are decided from where the basis vectors actually point on screen at a
    real point on the plane (the 3D point under the mask centroid), not from world-axis
    sign checks: those degenerate to ~0 for a wall parallel to the optical axis and for
    a horizontal ceiling/floor, where noise would mirror the quad nondeterministically.
    Hence the need for the camera intrinsics in the signature.
    """
    n = plane.normal.astype(np.float64)
    n = n / np.linalg.norm(n)
    origin = -plane.d * n
    world_down = np.array([0.0, 1.0, 0.0])
    u = np.cross(world_down, n)
    if np.linalg.norm(u) < 1e-3:               # ceiling/floor: pick camera-right
        u = np.cross(np.array([0.0, 0.0, 1.0]), n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)

    ys, xs = np.nonzero(plane.pixels)
    if len(xs):
        cx, cy = xs.mean() + 0.5, ys.mean() + 0.5
    else:                                      # degenerate: fall back to the principal point
        cx, cy = K[0, 2], K[1, 2]
    ray = np.array([(cx - K[0, 2]) / K[0, 0], (cy - K[1, 2]) / K[1, 1], 1.0])
    denom = float(np.dot(n, ray))
    t = -plane.d / denom if abs(denom) > 1e-9 else 1.0
    p = ray * t                                # 3D point on the plane under the centroid pixel

    if u[0] * p[2] - p[0] * u[2] <= 0:
        u = -u
    if v[1] * p[2] - p[1] * v[2] <= 0:
        v = -v
    return origin, u, v


def homography_plane_to_image(plane: Plane, K: np.ndarray) -> np.ndarray:
    origin, u, v = plane_basis(plane, K)
    M = np.stack([u, v, origin], axis=1)       # (3,3): [u v o]
    Hm = K @ M
    # Normalise by the Frobenius norm, not `Hm[2, 2]`: that entry is exactly 0 for any
    # plane whose normal has no z-component (a side wall parallel to the optical axis),
    # which would make every entry NaN/Inf. Only the perspective divide uses `Hm`, so
    # any nonzero overall scale describes the same homography.
    return Hm / np.linalg.norm(Hm)


def rectify_points(points_px: np.ndarray, H_img_from_plane: np.ndarray) -> np.ndarray:
    Hinv = np.linalg.inv(H_img_from_plane)
    p = np.concatenate([points_px, np.ones((len(points_px), 1))], axis=1) @ Hinv.T
    return p[:, :2] / p[:, 2:3]


def _apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ H.T
    return p[:, :2] / p[:, 2:3]


def _boundary_pixels(mask: np.ndarray) -> np.ndarray:
    """Pixel centres of the mask's outline (pixels adjacent to the outside)."""
    m = mask
    er = m.copy()
    er[1:] &= m[:-1]; er[:-1] &= m[1:]
    er[:, 1:] &= m[:, :-1]; er[:, :-1] &= m[:, 1:]
    by, bx = np.nonzero(m & ~er)
    return np.stack([bx, by], axis=1).astype(np.float64) + 0.5


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """z-component of the 2D cross product; np.cross no longer accepts 2D vectors."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _douglas_peucker(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    d = np.abs(_cross2(ab, pts - a)) / L if L > 1e-9 else np.linalg.norm(pts - a, axis=1)
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.concatenate([_douglas_peucker(pts[: i + 1], eps)[:-1], _douglas_peucker(pts[i:], eps)])
    return np.stack([a, b])


def _fit_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def _line_intersection(c1, d1, c2, d2):
    A = np.stack([d1, -d2], axis=1)
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, c2 - c1)
    return c1 + d1 * t[0]


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.hypot(gx, gy)


def _snap_line(c, d, grad, band_px, gain, sample_pts):
    """Shift the line along its normal (±band) to the strongest gradient response."""
    nrm = np.array([-d[1], d[0]])
    H, W = grad.shape
    best_off, best_val = 0.0, -1.0
    vals = []
    for off in np.arange(-band_px, band_px + 0.5, 1.0):
        p = sample_pts + nrm * off
        xi = np.clip(np.round(p[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(p[:, 1]).astype(int), 0, H - 1)
        v = float(np.median(grad[yi, xi]))
        vals.append(v)
        if v > best_val:
            best_val, best_off = v, off
    # `med` is the typical (non-edge) gradient level across the band, used as a noise
    # floor. It is routinely exactly 0 (flat colour), so requiring `med > 0` (the
    # reference guard) rejected every real edge, and a bare relative test against 0
    # would accept any sub-grey-level artefact -- hence the extra absolute floor.
    med = float(np.median(vals))
    if best_val > max(gain * med, 2.0):
        return c + nrm * best_off
    return c


def _row_extreme_points(mask: np.ndarray) -> np.ndarray:
    """Leftmost and rightmost pixel centre of every occupied row (≤ 2·H points).

    Every vertex of a pixel set's convex hull is an extreme pixel of its row, so hulling
    these points gives the same polygon as hulling all pixels — at ~1/100 of the input,
    which is what made `polygon_for_plane` the slowest step on a 2-vCPU box.
    """
    ys, xs = np.nonzero(mask)                    # row-major: xs ascend within each row
    if len(xs) == 0:
        return np.zeros((0, 2))
    rows, first = np.unique(ys, return_index=True)
    last = np.append(first[1:], len(xs)) - 1
    pts = np.concatenate([np.stack([xs[first], rows], 1), np.stack([xs[last], rows], 1)])
    return pts.astype(np.float64) + 0.5


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain convex hull, CCW, no repeated first/last point."""
    pts = np.unique(np.round(pts, 6), axis=0)   # sorted by x then y, duplicates dropped
    if len(pts) < 3:
        return pts

    def half(seq):
        hull: list[np.ndarray] = []
        for p in seq:
            while len(hull) >= 2 and _cross2(hull[-1] - hull[-2], p - hull[-2]) <= 0:
                hull.pop()
            hull.append(p)
        return hull

    lower = half(pts)
    upper = half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _bbox_fallback(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Pixel-centre bounding box (same +0.5 convention as everywhere else here)."""
    x0, x1 = xs.min() + 0.5, xs.max() + 0.5
    y0, y1 = ys.min() + 0.5, ys.max() + 0.5
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _fit_segment_line(a: np.ndarray, b: np.ndarray, boundary_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit an edge line to the real boundary pixels near chord `a`-`b`.

    Fitting the chord's own interpolated samples (the reference design) is a no-op that
    returns the chord back and leaves `_snap_line` sampling gradients along a straight
    interpolation instead of the mask. Use the boundary pixels within 3 px of the chord
    and inside the segment, falling back to the chord when fewer than 8 are found.
    """
    seg_len = np.linalg.norm(b - a)
    chord_samples = a + (b - a) * np.linspace(0, 1, max(8, int(seg_len)))[:, None]
    if seg_len < 1e-9 or len(boundary_pts) == 0:
        return chord_samples, _fit_line(chord_samples)
    d_unit = (b - a) / seg_len
    rel = boundary_pts - a
    proj = rel @ d_unit
    perp = np.abs(_cross2(d_unit, rel))
    sel = (perp < 3.0) & (proj >= 0) & (proj <= seg_len)
    pts_sel = boundary_pts[sel]
    if len(pts_sel) < 8:
        return chord_samples, _fit_line(chord_samples)
    return pts_sel, _fit_line(pts_sel)


def _build_polygon(simplified: np.ndarray, boundary_pts: np.ndarray, grad: np.ndarray, Hm: np.ndarray,
                   min_len: float, snap_band_px: int, snap_gain: float, right_angle_tol_deg: float) -> np.ndarray:
    """Fit/snap/straighten a line per long segment of `simplified`, then rebuild
    vertices from consecutive line intersections (raw vertex where a line is
    missing). Vertices shared by two nearly parallel lines are dropped, so the output has
    at most `len(simplified)` vertices."""
    lines = []  # (c, d) in image px, or None for 'keep raw vertex'
    n = len(simplified)
    for i in range(n):
        a, b = simplified[i], simplified[(i + 1) % n]
        seg_len = np.linalg.norm(b - a)
        if seg_len < min_len:
            lines.append(None)
            continue
        samples, (c, d) = _fit_segment_line(a, b, boundary_pts)
        c = _snap_line(c, d, grad, snap_band_px, snap_gain, samples)
        # Straighten in the rectified view if near 0° / 90°.
        rp = rectify_points(np.stack([c, c + d * 10]), Hm)
        rd = rp[1] - rp[0]
        ang = np.degrees(np.arctan2(rd[1], rd[0])) % 180
        if min(ang, 180 - ang) < right_angle_tol_deg:
            rd = np.array([1.0, 0.0])
        elif abs(ang - 90) < right_angle_tol_deg:
            rd = np.array([0.0, 1.0])
        p2 = _apply_h(Hm, np.stack([rp[0], rp[0] + rd]))
        d = p2[1] - p2[0]
        d /= np.linalg.norm(d)
        lines.append((c, d))

    # Rebuild the vertices. Two consecutive fitted lines that are nearly parallel are one
    # edge that Douglas-Peucker split (a door frame bows a wall's mask by a few px; both
    # halves then straighten to the SAME rectified axis): intersecting them is
    # ill-conditioned and threw vertices hundreds of px outside the wall on real photos,
    # so the shared vertex is dropped instead. A remaining intersection that lands far from
    # its Douglas-Peucker vertex is likewise distrusted in favour of the raw vertex.
    H, W = grad.shape
    max_jump = 0.1 * max(W, H)
    out = []
    for i in range(n):
        prev, cur = lines[i - 1], lines[i]
        if prev is not None and cur is not None:
            if abs(float(_cross2(prev[1], cur[1]))) < PARALLEL_SIN:
                continue
            p = _line_intersection(prev[0], prev[1], cur[0], cur[1])
            if p is None or np.linalg.norm(p - simplified[i]) > max_jump:
                p = simplified[i]
            out.append(p)
        else:
            out.append(simplified[i])
    return np.array(out, float)


def polygon_for_plane(plane: Plane, gray: np.ndarray, K: np.ndarray, *, eps_ratio: float = 0.006,
                      min_seg_ratio: float = 0.08, snap_band_px: int = 6, snap_gain: float = 1.8,
                      right_angle_tol_deg: float = 6.0) -> np.ndarray:
    H, W = plane.pixels.shape
    short = min(W, H)
    ys, xs = np.nonzero(plane.pixels)
    if len(xs) == 0:
        return np.zeros((0, 2))
    if len(xs) < 4:
        return _bbox_fallback(xs, ys)

    # Convex hull of the mask (via its per-row extreme pixels), not a traced boundary of
    # one connected component: `planes.merge_similar` produces disconnected same-plane
    # masks (a wall split by an occluder), which a contour tracer would silently drop.
    # Walls are straight-edged, convex shapes; the only source of concavity is foreground
    # occlusion, which the label mask (not the polygon) is responsible for representing.
    hull = _convex_hull(_row_extreme_points(plane.pixels))
    if len(hull) < 3:
        return _bbox_fallback(xs, ys)

    Hm = homography_plane_to_image(plane, K)
    grad = _gradient_magnitude(gray)
    boundary_pts = _boundary_pixels(plane.pixels)
    min_len = min_seg_ratio * short

    # Enforce the 4-12 vertex contract on the *simplification* first (cheap: no line
    # fitting/snapping yet) — final vertex count always equals len(simplified), since
    # _build_polygon emits exactly one vertex per input vertex.
    eps = eps_ratio * short
    simplified = None
    for _ in range(25):
        simplified = _douglas_peucker(np.concatenate([hull, hull[:1]]), eps)[:-1]
        if len(simplified) < 3:
            simplified = hull[:: max(1, len(hull) // 8)] if len(hull) >= 3 else hull
        if len(simplified) <= 12:
            break
        eps *= 1.5
    # Hard cap: 25 doublings of eps normally get below 12, but a pathological hull can
    # still come out longer, and the 4-12 vertex contract is not negotiable.
    simplified = simplified[:12]

    poly = _build_polygon(simplified, boundary_pts, grad, Hm, min_len, snap_band_px, snap_gain, right_angle_tol_deg)
    if len(poly) < 4:
        poly = _bbox_fallback(xs, ys)

    poly[:, 0] = np.clip(poly[:, 0], -0.05 * W, 1.05 * W)
    poly[:, 1] = np.clip(poly[:, 1], -0.05 * H, 1.05 * H)
    return poly


# An extension that makes the wall taller than this is a bad floor/ceiling fit, not a wall.
MAX_WALL_HEIGHT_M = 4.0


def _edge_v(plane_origin: np.ndarray, u: np.ndarray, v: np.ndarray, other: Plane | None, x_mid: float) -> float | None:
    """v-coordinate (plane frame, metres) where `other` (floor/ceiling) cuts this wall.

    None when `other` is missing or not roughly perpendicular to the wall's vertical axis
    (a slope, a tilted fit): the cut would then be a slanted line, not a wall edge.
    """
    if other is None:
        return None
    n = other.normal.astype(np.float64)
    nv, nu = float(n @ v), float(n @ u)
    if abs(nv) < 0.8 or abs(nu) > 0.2:
        return None
    return float(-(n @ plane_origin + float(other.d) + nu * x_mid) / nv)


def quad_for_plane(plane: Plane, polygon_px: np.ndarray, K: np.ndarray, *,
                   floor: Plane | None = None, ceiling: Plane | None = None) -> np.ndarray:
    """Bounding rectangle of the polygon in plane coordinates, back-projected to pixels.

    Returned order is TL, TR, BR, BL in the plane frame (u = image-right, v =
    image-down), matching the global "top = closer to the ceiling" contract.

    With `floor`/`ceiling` planes the rectangle is stretched down/up to where the wall
    meets them: a wall behind a bed or a sofa is only visible above the furniture, and
    the bounding box of that strip is neither the size the customer orders nor the scale
    the pattern has on the real wall. It only ever grows (the mask may legitimately reach
    past a noisy floor fit), and never past MAX_WALL_HEIGHT_M.
    """
    Hm = homography_plane_to_image(plane, K)
    pm = rectify_points(polygon_px, Hm)
    x0, y0 = pm.min(axis=0)
    x1, y1 = pm.max(axis=0)
    if floor is not None or ceiling is not None:
        origin, u, v = plane_basis(plane, K)
        yf = _edge_v(origin, u, v, floor, (x0 + x1) / 2)
        yc = _edge_v(origin, u, v, ceiling, (x0 + x1) / 2)
        top = min(y0, yc) if yc is not None else y0
        bottom = max(y1, yf) if yf is not None else y1
        if bottom - top <= MAX_WALL_HEIGHT_M:
            y0, y1 = top, bottom
        elif yf is not None and yf > y1 and yf - y0 <= MAX_WALL_HEIGHT_M:
            y1 = yf                          # the ceiling fit is the implausible one: floor only
    rect_m = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return _apply_h(Hm, rect_m)
