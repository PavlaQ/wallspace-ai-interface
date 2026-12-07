"""Image -> planes/polygons/folds/sizes (JSON) + label map. Pure orchestration.

Everything happens at the *analysis size* `(Wa, Ha)` the segmenter picks (the
photo's aspect ratio, long side capped): the class scores, the geometry point/
normal maps, the grayscale image the polygon fitter snaps edges to, and the label
map. Coordinates leave this module normalised to 0..1 of that size, so the client
can scale them to whatever resolution it displays the photo at.

Plane ids are assigned LAST, after ceiling/floor planes and under-filled hulls have
been dropped: the returned `planes` are sorted by `areaRatio` descending and numbered
1..N, and the label map plus every fold reference use those same final ids.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PIL import Image

from folds import find_folds
from maskops import open_mask
from geometry_model import GeometryModel
from measure import measure_quad, room_height_cm
from planes import Plane, classify_kind, fit_planes, merge_similar
from polygon import camera_matrix, polygon_for_plane, quad_for_plane
from segmentation import Segmenter

# Ceiling pixels whose normal is this far off vertical belong to a sloped ceiling
# (skos) — a paintable surface we treat like a wall — rather than to a flat ceiling.
SLOPE_TILT = (20.0, 75.0)

# Kinds we hand back to the client; ceiling/floor are only used for the room height.
WALL_KINDS = ("wall", "slope")

# Plausible physical wall dimensions, in cm. A quad vertex that lands near the
# plane's vanishing line rectifies to an enormous (or infinite) distance, so one bad
# corner can turn a 3 m wall into kilometres — or into `inf`/`nan`, which makes
# `round()` raise OverflowError and `json.dumps` emit a bare `NaN` literal the
# client cannot parse. Such a measurement is not a "large wall", it is a failed one:
# report no size instead of a fantasy the configurator would happily price. The
# range is far wider than the configurator's own 10–999 cm limits, so no real wall
# is ever rejected here.
SIZE_CM_RANGE = (20.0, 2000.0)

# A plane's mask must cover at least this fraction of its own convex hull. A real
# wall is a solid, convex-ish blob; a fit that spans the whole frame through a few
# scattered inlier strips (room4: an 825x249 cm "wall") does not, and only produces
# a quad the client would stretch the wallpaper across.
FILL_RATIO_MIN = 0.35
# Opening radius for plane masks, as a fraction of the shorter analysis side (see the plane loop).
OPEN_RADIUS_RATIO = 0.015

# Soft occluder edge, in logit units of (wall score - best rival score). The wallpaper is
# fully opaque down to SOFT_EDGE_FULL (the segmentation boundary itself) and gone at
# SOFT_EDGE_ZERO. Measured on the fixture rooms the margin drops ~0.7-1 logit per analysis
# px outside the wall, so the feather is ~1.5 analysis px (~2.5 px on the client) and ends
# inside the client's 3 px mask growth, which still bounds it. FULL must stay <= 0: a ramp
# starting inside the wall would let the bare wall show as a halo around furniture.
# Tuning knob: a more negative ZERO = softer edge, but the 3 px bound then clips it.
SOFT_EDGE_FULL, SOFT_EDGE_ZERO = 0.0, -1.2

# Above this horizontal FOV the focal recovery (and everything metric derived from
# it) gets unreliable, so every plane's confidence is penalised — spec §6.
WIDE_FOV_DEG = 100.0
WIDE_FOV_CONF_PENALTY = 0.3

# A quad/polygon vertex this far outside the frame means the rectification hit the
# plane's vanishing line: the coordinates are meaningless, not merely large.
COORD_SANITY_FACTOR = 5.0


def _py(o):
    """Recursively turn numpy scalars into plain Python numbers, non-finite -> None.

    `json.dumps` cannot serialise `np.float32`/`np.int64`/`np.ndarray`, and several of
    the upstream modules keep their own dtypes through arithmetic. It *will* happily
    emit a bare `NaN`/`Infinity` literal, which is not valid JSON and makes the
    client's `JSON.parse` throw — so every non-finite float becomes `null` here.
    """
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return _py(o.tolist())
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _resize_nn(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(a).resize(size, Image.NEAREST))


def _resize_vec(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize an (H, W, C) float map channel by channel."""
    if (a.shape[1], a.shape[0]) == size:
        return a.astype(np.float32, copy=False)
    chans = [
        np.asarray(Image.fromarray(np.ascontiguousarray(a[..., i], dtype=np.float32), mode="F").resize(size, Image.BILINEAR))
        for i in range(a.shape[-1])
    ]
    return np.stack(chans, axis=-1).astype(np.float32)


def _norm_pts(pts: np.ndarray, W: int, H: int) -> list[list[float]]:
    return [[round(float(x) / W, 5), round(float(y) / H, 5)] for x, y in pts]


def _size_cm(m) -> tuple[dict | None, float]:
    """(sizeCm, confidence) for a Measurement, or (None, 0.0) when implausible."""
    if m is None:
        return None, 0.0
    w_cm, h_cm = float(m.width_cm), float(m.height_cm)
    lo, hi = SIZE_CM_RANGE
    if not all(math.isfinite(v) and lo <= v <= hi for v in (w_cm, h_cm)):
        return None, 0.0
    conf = float(m.confidence)
    return {"width": round(w_cm), "height": round(h_cm)}, (round(conf, 2) if math.isfinite(conf) else 0.0)


def _empty(W: int, H: int) -> dict:
    return {
        "version": 1,
        "analysisSize": {"width": int(W), "height": int(H)},
        "fovDeg": None,
        "roomHeightCm": None,
        "roomHeightConfidence": 0.0,
        "planes": [],
        "folds": [],
    }


def _bbox_fallback(wall: np.ndarray, W: int, H: int, fov_deg: float | None = None) -> tuple[dict, np.ndarray]:
    """No usable geometry: one plane = the bounding box of the wall mask.

    Sizes are unknown without a metric point map, so `sizeCm` is null and the client
    falls back to asking the user for the wall width. `fov_deg` is passed in only
    when geometry *did* run and only its plane fit came up empty — that estimate is
    still worth handing to the client even though the planes are not.
    """
    labels = np.zeros((H, W), np.uint8)
    result = _empty(W, H)
    if fov_deg is not None and math.isfinite(float(fov_deg)):
        result["fovDeg"] = round(float(fov_deg), 1)
    if not wall.any():
        return result, labels
    ys, xs = np.nonzero(wall)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    labels[wall] = 1
    result["planes"] = [{
        "id": 1,
        "kind": "wall",
        "normal": [0.0, 0.0, -1.0],
        "polygon": _norm_pts(quad, W, H),
        "quad": _norm_pts(quad, W, H),
        "sizeCm": None,
        "confidence": 0.0,
        "areaRatio": round(float(wall.mean()), 4),
    }]
    return result, labels


def _polygon_area(poly_px: np.ndarray) -> float:
    """Shoelace area of a polygon in pixels (0.0 when degenerate/non-finite)."""
    if len(poly_px) < 3 or not np.isfinite(poly_px).all():
        return 0.0
    x, y = poly_px[:, 0], poly_px[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _mask_quad(mask: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL pixel bbox of a boolean mask — always finite, always in frame."""
    ys, xs = np.nonzero(mask)
    x0, x1 = float(xs.min()) + 0.5, float(xs.max()) + 0.5
    y0, y1 = float(ys.min()) + 0.5, float(ys.max()) + 0.5
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _stats(W: int = 0, H: int = 0) -> dict:
    return {"ms_seg": 0.0, "ms_geo": 0.0, "ms_fit": 0.0, "ms_total": 0.0,
            "planes": 0, "folds": 0, "fov": None, "fallback": "none", "w": int(W), "h": int(H)}


def _attach(result: dict, stats: dict, t0: float) -> dict:
    """Finish the per-request stats and hang them off the payload under a private key.

    `main` pops `_stats` before serialising, so the JSON contract the client sees is
    unchanged; this only exists so the request log line can report real timings
    without `analyze()` growing a third return value that every caller must unpack.
    """
    stats["ms_total"] = round((time.perf_counter() - t0) * 1000, 1)
    stats["planes"] = len(result.get("planes", []))
    stats["folds"] = len(result.get("folds", []))
    stats["fov"] = result.get("fovDeg")
    result["_stats"] = stats
    return result


def analyze(img: Image.Image, segmenter: Segmenter, geometry: GeometryModel, *,
            geometry_short_side: int = 512, plane_min_area: float = 0.015,
            plane_max_count: int = 6, snap_band_px: int = 6,
            extras: dict | None = None) -> tuple[dict, np.ndarray]:
    """Run both models and assemble the /analyze payload.

    Returns (JSON-serialisable dict, label map (Ha, Wa) uint8 where the value is the
    plane id from that dict, 0 = no plane). The dict carries a private `_stats` key
    with per-stage timings that `main` pops before serialising. When planes were fitted
    and `extras` is given, `extras["alpha"]` receives the (Ha, Wa) uint8 soft wall-coverage
    map (kept out of the dict, which must stay JSON-serialisable).
    """
    t0 = time.perf_counter()
    t = time.perf_counter()
    scores, (W, H) = segmenter.class_scores(img)
    stats = _stats(W, H)
    stats["ms_seg"] = round((time.perf_counter() - t) * 1000, 1)
    stack = np.stack([scores["wall"], scores["ceiling"], scores["floor"], scores["other"]])
    arg = stack.argmax(axis=0)
    wall, ceiling, floor = arg == 0, arg == 1, arg == 2

    if not getattr(geometry, "available", False):
        stats["fallback"] = "no_geometry"
        result, labels = _bbox_fallback(wall, W, H)
        return _attach(result, stats, t0), labels
    t = time.perf_counter()
    try:
        # Never ask the geometry model for more short-side pixels than the analysis
        # itself works in: those extra pixels are resampled straight back down.
        geo = geometry.run(img, max(1, min(geometry_short_side, min(W, H))))
    except RuntimeError:
        # Too few valid pixels / focal recovery failed. A wall bbox is still far more
        # useful to the client than a hard 500.
        stats["ms_geo"] = round((time.perf_counter() - t) * 1000, 1)
        stats["fallback"] = "geometry_error"
        result, labels = _bbox_fallback(wall, W, H)
        return _attach(result, stats, t0), labels

    points = _resize_vec(geo.points, (W, H))
    normals = _resize_vec(geo.normals, (W, H))
    nn = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, nn, out=np.zeros_like(normals), where=nn > 1e-6)
    valid = _resize_nn(geo.valid.astype(np.uint8), (W, H)) > 0
    stats["ms_geo"] = round((time.perf_counter() - t) * 1000, 1)
    t = time.perf_counter()

    tilt = np.degrees(np.arccos(np.clip(np.abs(normals[..., 1]), 0, 1)))
    slope_from_ceiling = ceiling & (tilt > SLOPE_TILT[0]) & (tilt < SLOPE_TILT[1])
    candidates = (wall | slope_from_ceiling) & valid
    # Soft coverage for the client's occluder mask (see SOFT_EDGE_*). A sloped ceiling is
    # paintable, so there the ceiling score counts for the surface instead of against it.
    own = np.where(slope_from_ceiling, np.maximum(scores["wall"], scores["ceiling"]), scores["wall"])
    rival = np.maximum(scores["other"], scores["floor"])
    rival = np.where(slope_from_ceiling, rival, np.maximum(rival, scores["ceiling"]))
    alpha = np.clip((own - rival - SOFT_EDGE_ZERO) / (SOFT_EDGE_FULL - SOFT_EDGE_ZERO), 0, 1)
    alpha = np.round(alpha * 255).astype(np.uint8)

    planes = merge_similar(fit_planes(points, normals, candidates,
                                      max_planes=plane_max_count, min_area=plane_min_area), points)
    # Floor/ceiling planes are fitted separately and only feed the room height, which
    # is meaningless without a metric point map — so skip that fit entirely when the
    # geometry model came back non-metric. Ids 100+ keep them out of the wall range.
    aux: list[Plane] = []
    if geo.metric:
        aux = fit_planes(points, normals, (floor | (ceiling & ~slope_from_ceiling)) & valid,
                         max_planes=2, min_area=0.03)
        for i, p in enumerate(aux, start=100):
            p.id = i

    kinds = {}
    kept: list[Plane] = []
    # Thin misclassified streaks (a sofa back, a skirting board) get pulled into a wall
    # plane by RANSAC and stretch its convex hull — and so its quad and cm size — far past
    # the wall. Open each mask by ~1.5 % of the shorter side before anything downstream
    # (polygon, quad, measurement, labels) sees it; a plane that loses most of its pixels
    # to the opening was nothing but streaks.
    open_r = max(3, round(OPEN_RADIUS_RATIO * min(W, H)))
    for p in planes:
        kind = classify_kind(p)
        if kind not in WALL_KINDS:
            continue
        opened = open_mask(p.pixels, open_r)
        if opened.sum() < plane_min_area * W * H:
            continue
        p.pixels = opened
        p.area_ratio = float(opened.mean())
        kept.append(p)
        kinds[id(p)] = kind
    kept.sort(key=lambda p: -p.area_ratio)

    if not kept:
        stats["ms_fit"] = round((time.perf_counter() - t) * 1000, 1)
        stats["fallback"] = "no_planes"
        result, labels = _bbox_fallback(wall, W, H, geo.fov_deg)
        return _attach(result, stats, t0), labels

    K = camera_matrix(geo.fov_deg, W, H)
    gray = np.asarray(img.resize((W, H), Image.BILINEAR).convert("L"), np.float32)

    # Fit the outline first and drop the planes whose mask barely fills it: the final
    # ids must be 1..N over the planes the client actually receives.
    survivors: list[tuple[Plane, np.ndarray]] = []
    for p in kept:
        poly = polygon_for_plane(p, gray, K, snap_band_px=snap_band_px)
        if len(poly) < 3:
            continue
        hull_area = _polygon_area(poly)
        if hull_area > 0 and float(p.pixels.sum()) / hull_area < FILL_RATIO_MIN:
            continue
        survivors.append((p, poly))

    if not survivors:
        stats["ms_fit"] = round((time.perf_counter() - t) * 1000, 1)
        stats["fallback"] = "no_planes"
        result, labels = _bbox_fallback(wall, W, H, geo.fov_deg)
        return _attach(result, stats, t0), labels

    for new_id, (p, _poly) in enumerate(survivors, start=1):
        p.id = new_id

    wide_fov = math.isfinite(float(geo.fov_deg)) and float(geo.fov_deg) > WIDE_FOV_DEG
    coord_limit = COORD_SANITY_FACTOR * max(W, H)

    def _sane(a: np.ndarray) -> bool:
        return bool(np.isfinite(a).all() and (np.abs(a) <= coord_limit).all())

    labels = np.zeros((H, W), np.uint8)
    out_planes = []
    quads: dict[int, np.ndarray] = {}
    kept = [p for p, _ in survivors]
    # Stretch upright walls to the floor (and the flat ceiling): see `quad_for_plane`. Under
    # a roof slope the wall ends at the slope, not at the flat ceiling further up, so there
    # only the floor is used.
    aux_kind = {id(p): classify_kind(p) for p in aux}
    floor_pl = max((p for p in aux if aux_kind[id(p)] == "floor"), key=lambda p: p.area_ratio, default=None)
    ceil_pl = max((p for p in aux if aux_kind[id(p)] == "ceiling"), key=lambda p: p.area_ratio, default=None)
    if any(kinds[id(p)] == "slope" for p in kept):
        ceil_pl = None
    for p, poly in survivors:
        wall_kind = kinds[id(p)] == "wall"
        quad = quad_for_plane(p, poly, K, floor=floor_pl if wall_kind else None,
                              ceiling=ceil_pl if wall_kind else None)
        # A vertex near the plane's vanishing line rectifies to an absurd (or non-
        # finite) pixel: emitting it would put a `null` inside a coordinate pair, which
        # the client cannot draw. Fall back to the mask's own bbox and disown the size.
        bad = not _sane(poly) or not _sane(quad)
        if bad:
            bbox = _mask_quad(p.pixels)
            if not _sane(poly):
                poly = bbox
            quad = bbox
        quads[p.id] = quad
        size_cm, conf = (None, 0.0) if bad else _size_cm(measure_quad(p, quad, K, geo.metric))
        if wide_fov:
            conf = round(max(0.0, conf - WIDE_FOV_CONF_PENALTY), 2)
        labels[p.pixels] = p.id
        out_planes.append({
            "id": int(p.id),
            "kind": kinds[id(p)],
            "normal": [round(float(v), 4) for v in p.normal],
            "polygon": _norm_pts(poly, W, H),
            "quad": _norm_pts(quad, W, H),
            "sizeCm": size_cm,
            "confidence": conf,
            "areaRatio": round(float(p.area_ratio), 4),
        })

    folds = find_folds(kept, K, quads)
    rh, rconf = room_height_cm(aux, K, {p.id: classify_kind(p) for p in aux}) if aux else (None, 0.0)
    if rh is not None and not math.isfinite(float(rh)):
        rh, rconf = None, 0.0
    stats["ms_fit"] = round((time.perf_counter() - t) * 1000, 1)

    result = _empty(W, H)
    result.update({
        "fovDeg": round(float(geo.fov_deg), 1),
        "roomHeightCm": None if rh is None else round(float(rh)),
        "roomHeightConfidence": round(float(rconf), 2),
        "planes": out_planes,
        "folds": [{"a": int(f.a), "b": int(f.b), "edge": _norm_pts(f.edge_px, W, H),
                   "sideA": f.side_a, "sideB": f.side_b} for f in folds],
    })
    if extras is not None:
        extras["alpha"] = alpha
    return _attach(_py(result), stats, t0), labels
