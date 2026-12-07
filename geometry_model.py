"""Monocular geometry (point map + normals + FOV) via an ONNX model.

The default model is MoGe-2 ViT-S (see README "Model geometrii: decyzja"). Its raw
forward() returns an *affine-invariant* point map (unknown z-shift, unknown focal),
a normal map, a validity mask and a metric scale. We recover focal/shift here with a
small least-squares search, then apply the metric scale.

Model I/O (from README, authoritative — see "Model geometrii: decyzja"):
  Inputs:  `image` [B,3,H,W] float32, RGB/255 only (ImageNet mean/std normalisation
           is baked into the graph itself; do NOT normalise again); `num_tokens`
           int64 scalar, controls ViT cost not input resolution (we default to
           1200). H×W need not be a multiple of 14 — the model resamples internally
           and returns outputs at the input H×W.
  Outputs: `points` [B,H,W,3] float32 affine-invariant point map (unknown z-shift,
           unknown focal — NOT metric); `normal` [B,H,W,3] float32 unit vectors;
           `mask` [B,H,W] float32 sigmoid, threshold 0.5; `scale` [B] float32
           metric scale (called `metric_scale` in the docs, `scale` in the graph).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

MIN_VALID_RATIO = 0.02


def ensure_enough_valid(valid: np.ndarray, min_ratio: float = MIN_VALID_RATIO) -> None:
    """Raise when the model marked too few pixels valid to recover geometry from."""
    if valid.size == 0 or valid.mean() < min_ratio:
        raise RuntimeError(f"geometry: only {int(valid.sum())} valid pixels (< {min_ratio:.0%})")


@dataclass
class GeometryResult:
    points: np.ndarray
    normals: np.ndarray
    valid: np.ndarray
    fov_deg: float
    metric: bool


def normals_from_points(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Cross product of central differences, oriented so that n·p < 0 (faces camera)."""
    H, W, _ = points.shape
    p = points.astype(np.float64)
    dx = np.zeros_like(p)
    dy = np.zeros_like(p)
    dx[:, 1:-1] = (p[:, 2:] - p[:, :-2]) * 0.5
    dy[1:-1, :] = (p[2:, :] - p[:-2, :]) * 0.5
    n = np.cross(dx, dy)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 1e-9)
    flip = (n * p).sum(axis=-1) > 0
    n[flip] *= -1
    n[~valid] = 0
    return n.astype(np.float32)


def recover_fov_from_affine_points(points_affine: np.ndarray, valid: np.ndarray) -> tuple[float, np.ndarray]:
    """Find (focal, z_shift) so that shifted points reproject onto the pixel grid.

    Grid search over FOV, closed-form shift per FOV (least squares on x and y),
    then a fine local refinement. Good to ~1° on clean geometry.
    """
    H, W, _ = points_affine.shape
    ys, xs = np.nonzero(valid)
    if len(xs) > 20000:
        sel = np.random.default_rng(0).choice(len(xs), 20000, replace=False)
        ys, xs = ys[sel], xs[sel]
    P = points_affine[ys, xs].astype(np.float64)
    U = xs + 0.5 - W / 2
    V = ys + 0.5 - H / 2

    def solve_shift(f: float) -> tuple[float, float]:
        # u = f*x/(z+s)  ->  u*(z+s) = f*x  ->  s*u = f*x - u*z  (linear in s)
        a = np.concatenate([U, V])
        b = np.concatenate([f * P[:, 0] - U * P[:, 2], f * P[:, 1] - V * P[:, 2]])
        s = float((a @ b) / max(a @ a, 1e-9))
        z = P[:, 2] + s
        ok = z > 1e-3
        if ok.sum() < 10:
            return s, np.inf
        err = np.hypot(f * P[ok, 0] / z[ok] - U[ok], f * P[ok, 1] / z[ok] - V[ok]).mean()
        return s, err

    best = (np.inf, 70.0, 0.0)
    for fov in np.arange(30, 121, 2.0):
        f = (W / 2) / np.tan(np.radians(fov) / 2)
        s, err = solve_shift(f)
        if err < best[0]:
            best = (err, fov, s)
    for fov in np.arange(best[1] - 2, best[1] + 2.01, 0.25):
        f = (W / 2) / np.tan(np.radians(fov) / 2)
        s, err = solve_shift(f)
        if err < best[0]:
            best = (err, fov, s)
    if best[0] == np.inf:
        raise RuntimeError("geometry: focal/shift recovery failed")
    _, fov, s = best
    fixed = points_affine.copy()
    fixed[..., 2] += s
    return float(fov), fixed


class GeometryModel:
    def __init__(self, path: str | None, threads: int = 2, num_tokens: int = 1200):
        self.num_tokens = num_tokens
        self._session = None
        self._image_input = None
        self._num_tokens_input = None
        self._outs: dict[str, int] = {}
        if path and os.path.exists(path):
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
            in_names = {i.name for i in self._session.get_inputs()}
            if "image" not in in_names:
                raise ValueError(f"expected 'image' input, got {in_names}")
            if "num_tokens" not in in_names:
                raise ValueError(f"expected 'num_tokens' input, got {in_names}")
            self._image_input = "image"
            self._num_tokens_input = "num_tokens"
            self._outs = {o.name: i for i, o in enumerate(self._session.get_outputs())}
            for required in ("points", "normal", "mask", "scale"):
                if required not in self._outs:
                    raise ValueError(f"expected '{required}' output, got {list(self._outs)}")

    @property
    def available(self) -> bool:
        return self._session is not None

    def run(self, img: Image.Image, short_side: int) -> GeometryResult:
        if not self.available:
            raise RuntimeError("geometry model not loaded")
        w, h = img.size
        scale = short_side / min(w, h)
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        arr = np.asarray(img.convert("RGB").resize((tw, th), Image.BILINEAR), np.float32) / 255.0
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], np.float32)
        feed = {
            self._image_input: x,
            self._num_tokens_input: np.asarray(self.num_tokens, dtype=np.int64),
        }
        outs = self._session.run(None, feed)

        points = outs[self._outs["points"]][0]   # (H,W,3)
        normal = outs[self._outs["normal"]][0]   # (H,W,3)
        mask = outs[self._outs["mask"]][0]       # (H,W)
        scale_out = outs[self._outs["scale"]]    # (B,)

        valid = mask > 0.5
        ensure_enough_valid(valid)

        fov, fixed = recover_fov_from_affine_points(points.astype(np.float32), valid)
        metric_scale = float(np.asarray(scale_out).reshape(-1)[0])
        metric = bool(np.isfinite(metric_scale))
        if metric:
            fixed = fixed * metric_scale

        n = normal.astype(np.float64)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        flip = (n * fixed).sum(axis=-1) > 0
        n[flip] *= -1
        n[~valid] = 0

        return GeometryResult(
            points=fixed.astype(np.float32),
            normals=n.astype(np.float32),
            valid=valid,
            fov_deg=fov,
            metric=metric,
        )
