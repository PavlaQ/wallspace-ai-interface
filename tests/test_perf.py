"""Dev-machine performance guard for /analyze.

This is NOT the product budget check — it is a coarse regression guard so a future
change that accidentally makes /analyze much slower fails CI/local runs instead of
silently shipping. Measured on this M2 Pro (onnxruntime 1.30.0, ORT_THREADS default,
SegFormer-b4 + MoGe-2 ViT-S at GEOMETRY_INPUT_SIZE=512/GEOMETRY_NUM_TOKENS=1200):
4.7-6.3 s per real room photo. The 8.0 s threshold below leaves generous headroom
above that range without being so loose it stops catching real regressions.

The actual 5 s product budget (see README "Wydajność") is verified on Cloud Run
(2 vCPU, 4 GiB), which is slower than this dev machine and the only environment
that matters for the SLA — this test does not attempt to reproduce it.

Skips (does not fail) when the real weights or the fixture photo are not on disk,
since the weights are gitignored and not available in every checkout/CI environment.

It runs on a real room photo, not a flat synthetic frame: a blank image produces no
wall pixels at all, so plane fitting, polygon snapping and fold detection — the whole
numpy half of the pipeline — would never execute and the guard would only time the
two ONNX sessions. The `planes` assertion keeps that honest.
"""
import os

import pytest
from PIL import Image

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "rooms", "any.jpg")

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.environ.get("MODEL_PATH", "model.onnx"))
    or not os.path.exists(os.environ.get("GEOMETRY_MODEL_PATH", "model_geometry.onnx"))
    or not os.path.exists(FIXTURE),
    reason="models or fixture photo not present",
)


def test_analyze_under_dev_budget():
    import time

    import main
    from analysis import analyze

    img = Image.open(FIXTURE)
    analyze(img, main.segmenter, main.geometry, geometry_short_side=main.GEOMETRY_INPUT_SIZE)  # warm

    t0 = time.perf_counter()
    result, _ = analyze(img, main.segmenter, main.geometry, geometry_short_side=main.GEOMETRY_INPUT_SIZE)
    elapsed = time.perf_counter() - t0
    assert len(result["planes"]) > 0, "no planes fitted — the numpy stage never ran"
    assert elapsed < 8.0, f"/analyze took {elapsed:.2f}s on a real room photo, expected < 8.0s"
