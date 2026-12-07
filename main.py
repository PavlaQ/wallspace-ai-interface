"""
WallSpace AI inference service.

A tiny, dependency-light FastAPI service that runs SegFormer (ADE20K) wall
segmentation and MoGe-2 monocular geometry on CPU via onnxruntime. Designed for
Google Cloud Run:

  - models are baked into the image at build time (no runtime dependency on HF),
  - models + a warm-up inference run once at startup,
  - one endpoint per job so it can grow into a shared "AI backend"
    (called by the Next shop AND by n8n over HTTP).

Endpoints:
  - `POST /segment` returns a PNG mask (white = wall) sized to the uploaded image.
    The browser does all the geometry/warping/compositing — only the model moved here.
  - `POST /analyze` returns `multipart/mixed` with the room analysis (planes,
    polygons, folds, physical sizes; see `analysis.py`) plus an 8-bit PNG label map.

Both handlers are plain `def`, not `async def`: each one burns ~5 s of synchronous
CPU (onnxruntime + numpy), which on the event loop would stall every other request
on the instance. Starlette runs sync handlers in its threadpool instead. Cloud Run
concurrency is set to 1 (see README) because ORT already uses both vCPUs.
"""

import io
import json
import os
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image

from analysis import analyze
from geometry_model import GeometryModel
from segmentation import Segmenter

# --- Config -----------------------------------------------------------------

MODEL_PATH = os.environ.get("MODEL_PATH", "model.onnx")
GEOMETRY_MODEL_PATH = os.environ.get("GEOMETRY_MODEL_PATH", "model_geometry.onnx")
API_SECRET = os.environ.get("API_SECRET")  # if set, every request must send it
# Match the model's training resolution: 512 for b0–b4, 640 for b5.
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", "512"))
# Longest side cap when running at the photo's own aspect ratio, and the size
# everything downstream of the segmenter (planes, polygons, labels) works in.
MAX_SIDE = int(os.environ.get("MAX_SIDE", "768"))
# Test-time augmentation: also run the horizontally-flipped photo and average the
# logits. Smoother, more stable wall edges for ~2x compute. Off by default on 2 vCPU.
TTA_FLIP = os.environ.get("TTA_FLIP", "0") == "1"
THREADS = int(os.environ.get("ORT_THREADS", "2"))
# Geometry model: shorter side of its input, and `num_tokens` (ViT cost, not input
# resolution — see README "Model geometrii"). 512 / 1200 is the benchmarked combo.
GEOMETRY_INPUT_SIZE = int(os.environ.get("GEOMETRY_INPUT_SIZE", "512"))
GEOMETRY_NUM_TOKENS = int(os.environ.get("GEOMETRY_NUM_TOKENS", "1200"))
# HF revision the geometry weights are pinned to in the Dockerfile; reported by
# /health so a deployed instance can be traced back to an exact file.
GEOMETRY_MODEL_REVISION = os.environ.get("GEOMETRY_MODEL_REVISION",
                                         "e50ffda41565591092adea54c6ac83d6212e1e23")
# Plane-fitting knobs (see `analysis.analyze`), exposed so a deployment can be tuned
# without a rebuild.
PLANE_MIN_AREA = float(os.environ.get("PLANE_MIN_AREA", "0.015"))
PLANE_MAX_COUNT = int(os.environ.get("PLANE_MAX_COUNT", "6"))
SNAP_BAND_PX = int(os.environ.get("SNAP_BAND_PX", "6"))

# --- Limits -----------------------------------------------------------------

# Hard caps on what a single request may make this process allocate. 12 MB covers
# any phone photo; 40 MP is well above a 12 MP camera and below the point where a
# decoded RGB frame (40 MP -> 120 MB) threatens the instance's memory.
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.environ.get("MAX_IMAGE_PIXELS", "40000000"))
# Pillow's own decompression-bomb guard, kept in step with our explicit check.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# --- Models -----------------------------------------------------------------

# Tests (and local work on a checkout without the gitignored weights) import this
# module without `model.onnx` on disk; `segmenter` is then None and monkeypatched.
if not os.path.exists(MODEL_PATH) and os.environ.get("ALLOW_MISSING_MODEL") == "1":
    segmenter = None
else:
    segmenter = Segmenter(MODEL_PATH, THREADS, INPUT_SIZE, MAX_SIDE, TTA_FLIP)

# Missing geometry weights are NOT fatal: /analyze degrades to a wall bounding box.
geometry = GeometryModel(GEOMETRY_MODEL_PATH, THREADS, num_tokens=GEOMETRY_NUM_TOKENS)

# --- App --------------------------------------------------------------------

BOUNDARY = "wallspace-analysis"


def _log(**fields) -> None:
    """One structured JSON line per request on stdout (Cloud Logging parses it)."""
    print(json.dumps(fields, separators=(",", ":")), flush=True)


def _warmup() -> None:
    # First inference is slow (graph alloc/optimization). Do it now so the first
    # real request after a cold start isn't extra slow on top of the boot time.
    # Use a representative 4:3 landscape frame, not a square: with dynamic H/W a
    # square warms up shapes no real photo ever hits.
    blank = Image.new("RGB", (672, 512), (0, 0, 0))
    if segmenter is not None:
        segmenter.logits(blank)
    if geometry.available:
        try:
            geometry.run(blank, GEOMETRY_INPUT_SIZE)
        except RuntimeError:
            # A flat black frame can legitimately come back with too few valid
            # pixels; the graph is warm either way, so never fail startup over it.
            pass


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    _warmup()
    yield


class LimitUploadSizeMiddleware:
    """Reject an oversized body from its declared `Content-Length`, before reading it.

    Pure ASGI so it runs ahead of every route, dependency and multipart parse: a huge
    upload is answered with 413 without ever being buffered into memory or to disk.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            for name, value in scope.get("headers", []):
                if name.lower() != b"content-length":
                    continue
                try:
                    declared = int(value)
                except ValueError:
                    break
                if declared > MAX_UPLOAD_BYTES:
                    await JSONResponse({"detail": "image too large"}, status_code=413)(scope, receive, send)
                    return
                break
        await self.app(scope, receive, send)


app = FastAPI(title="WallSpace AI inference", lifespan=lifespan)
app.add_middleware(LimitUploadSizeMiddleware)


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "model": segmenter is not None,
        "dynamic_hw": segmenter.dynamic_hw if segmenter is not None else None,
        "tta_flip": TTA_FLIP,
        "geometry": geometry.available,
        "geometry_model": os.path.basename(GEOMETRY_MODEL_PATH) if geometry.available else None,
        "geometry_model_revision": GEOMETRY_MODEL_REVISION,
        "geometry_num_tokens": GEOMETRY_NUM_TOKENS,
        "geometry_input_size": GEOMETRY_INPUT_SIZE,
    }


def _check_key(x_api_key: str | None) -> None:
    if not API_SECRET:
        return
    # Constant time: a plain `!=` leaks the shared secret one byte at a time to an
    # attacker who can measure the response.
    if x_api_key is None or not secrets.compare_digest(x_api_key, API_SECRET):
        raise HTTPException(status_code=401, detail="bad api key")


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Route dependency: resolved before the handler's `File(...)` body field."""
    _check_key(x_api_key)


def _require_segmenter() -> Segmenter:
    if segmenter is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return segmenter


def _read_image(image: UploadFile) -> Image.Image:
    """Decode the upload synchronously (the handlers run in Starlette's threadpool)."""
    try:
        data = image.file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image") from None
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="image too large")
    try:
        im = Image.open(io.BytesIO(data))
        w, h = im.size
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image") from None
    if w * h > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="image too large")
    try:
        return im.convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image") from None


@app.post("/segment", dependencies=[Depends(require_api_key)])
def segment(image: UploadFile = File(...)) -> Response:
    t0 = time.perf_counter()
    seg = _require_segmenter()
    img = _read_image(image)
    png = seg.wall_mask_png(img)
    _log(ev="segment", ms_total=round((time.perf_counter() - t0) * 1000, 1),
         w=img.width, h=img.height, bytes=len(png))
    return Response(content=png, media_type="image/png")


@app.post("/analyze", dependencies=[Depends(require_api_key)])
def analyze_endpoint(image: UploadFile = File(...)) -> Response:
    seg = _require_segmenter()
    img = _read_image(image)
    result, labels = analyze(img, seg, geometry, geometry_short_side=GEOMETRY_INPUT_SIZE,
                             plane_min_area=PLANE_MIN_AREA, plane_max_count=PLANE_MAX_COUNT,
                             snap_band_px=SNAP_BAND_PX, extras=(extras := {}))
    # `_stats` is internal telemetry: it never reaches the client contract.
    stats = result.pop("_stats", {})
    # Labels PNG: grayscale plane ids, or RGB with R = plane id, G = soft wall coverage
    # (the client feathers furniture edges with it; older clients only read R).
    alpha = extras.get("alpha")
    if alpha is not None:
        labels = np.dstack([labels, alpha, np.zeros_like(labels)])
    png = io.BytesIO()
    Image.fromarray(labels).save(png, format="PNG", optimize=True)
    body = (
        f"--{BOUNDARY}\r\nContent-Type: application/json\r\nContent-Disposition: form-data; name=\"analysis\"\r\n\r\n".encode()
        + json.dumps(result, separators=(",", ":")).encode()
        + f"\r\n--{BOUNDARY}\r\nContent-Type: image/png\r\nContent-Disposition: form-data; name=\"labels\"\r\n\r\n".encode()
        + png.getvalue()
        + f"\r\n--{BOUNDARY}--\r\n".encode()
    )
    _log(ev="analyze", **stats)
    return Response(content=body, media_type=f"multipart/mixed; boundary={BOUNDARY}")
