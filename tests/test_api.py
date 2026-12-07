import io
import json
import warnings

with warnings.catch_warnings():
    # Importing `starlette.testclient` touches anyio's deprecated
    # `anyio.abc.BlockingPortal` alias (anyio >= 4.15). It is third-party and
    # unfixable from here, but it aborts collection under
    # `-W error::DeprecationWarning`, so silence exactly that one message.
    warnings.filterwarnings("ignore", message="The anyio.abc.BlockingPortal alias is deprecated",
                            category=DeprecationWarning)
    from fastapi.testclient import TestClient

from PIL import Image

import main
from tests import synth
from tests.test_analysis import FakeGeometry, FakeSegmenter


def _parse_multipart(body: bytes, boundary: str) -> dict[str, bytes]:
    parts = {}
    for raw in body.split(f"--{boundary}".encode()):
        raw = raw.strip(b"\r\n")
        if not raw or raw == b"--":
            continue
        head, _, payload = raw.partition(b"\r\n\r\n")
        name = head.split(b'name="')[1].split(b'"')[0].decode()
        parts[name] = payload
    return parts


def test_analyze_endpoint_returns_multipart(monkeypatch):
    scene = synth.single_wall(20, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(main, "segmenter", FakeSegmenter(scene))
    monkeypatch.setattr(main, "geometry", FakeGeometry(scene))
    buf = io.BytesIO()
    Image.fromarray(scene.rgb).save(buf, format="JPEG")
    client = TestClient(main.app)
    r = client.post("/analyze", files={"image": ("room.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    ctype = r.headers["content-type"]
    assert ctype.startswith("multipart/mixed")
    boundary = ctype.split("boundary=")[1]
    parts = _parse_multipart(r.content, boundary)
    analysis = json.loads(parts["analysis"])
    assert analysis["planes"][0]["kind"] == "wall"
    labels = Image.open(io.BytesIO(parts["labels"]))
    assert labels.size == (160, 120)
    assert labels.mode == "RGB"   # R = plane id, G = soft wall coverage


def test_analyze_rejects_bad_api_key(monkeypatch):
    monkeypatch.setattr(main, "API_SECRET", "s3cret")
    client = TestClient(main.app)
    r = client.post("/analyze", files={"image": ("room.jpg", b"xx", "image/jpeg")})
    assert r.status_code == 401


# --- Controller rulings: regression cover ------------------------------------


def test_analyze_multipart_envelope_is_exactly_as_specified(monkeypatch):
    scene = synth.single_wall(20, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(main, "segmenter", FakeSegmenter(scene))
    monkeypatch.setattr(main, "geometry", FakeGeometry(scene))
    buf = io.BytesIO()
    Image.fromarray(scene.rgb).save(buf, format="JPEG")
    client = TestClient(main.app)
    r = client.post("/analyze", files={"image": ("room.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    assert r.headers["content-type"] == "multipart/mixed; boundary=wallspace-analysis"
    parts = _parse_multipart(r.content, "wallspace-analysis")
    assert set(parts) == {"analysis", "labels"}
    assert json.loads(parts["analysis"])["version"] == 1
    assert parts["labels"].startswith(b"\x89PNG\r\n\x1a\n")


def test_endpoints_return_503_when_the_model_is_not_loaded(monkeypatch):
    monkeypatch.setattr(main, "segmenter", None)
    client = TestClient(main.app)
    for endpoint in ("/segment", "/analyze"):
        r = client.post(endpoint, files={"image": ("room.jpg", b"xx", "image/jpeg")})
        assert r.status_code == 503, endpoint
        assert r.json() == {"detail": "model not loaded"}, endpoint


def test_analyze_accepts_the_right_key_and_rejects_a_same_length_wrong_one(monkeypatch):
    scene = synth.single_wall(20, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(main, "segmenter", FakeSegmenter(scene))
    monkeypatch.setattr(main, "geometry", FakeGeometry(scene))
    monkeypatch.setattr(main, "API_SECRET", "s3cret")
    buf = io.BytesIO()
    Image.fromarray(scene.rgb).save(buf, format="JPEG")
    client = TestClient(main.app)
    files = {"image": ("room.jpg", buf.getvalue(), "image/jpeg")}
    assert client.post("/analyze", files=files, headers={"X-API-Key": "s3cret"}).status_code == 200
    # Same length, one byte different: `secrets.compare_digest` still rejects it, and
    # does so without the early-exit timing a plain `!=` would leak.
    assert client.post("/analyze", files=files, headers={"X-API-Key": "s3crXt"}).status_code == 401
    assert client.post("/analyze", files=files).status_code == 401


def test_key_check_uses_a_constant_time_comparison():
    import inspect
    import secrets as secrets_module
    assert "compare_digest" in inspect.getsource(main._check_key)
    assert main.secrets is secrets_module


def test_oversized_declared_body_is_rejected_with_413_before_it_is_read(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(main, "segmenter", None)      # would be a 503 if the body got that far
    client = TestClient(main.app)
    r = client.post("/analyze", content=b"x" * 4096,
                    headers={"Content-Type": "application/octet-stream", "Content-Length": "4096"})
    assert r.status_code == 413
    assert r.json() == {"detail": "image too large"}


def test_body_within_the_limit_still_reaches_the_handler(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 12 * 1024 * 1024)
    monkeypatch.setattr(main, "segmenter", None)
    client = TestClient(main.app)
    r = client.post("/analyze", files={"image": ("room.jpg", b"xx", "image/jpeg")})
    assert r.status_code == 503                        # got past the size middleware


def test_image_with_too_many_decoded_pixels_is_rejected_with_413(monkeypatch):
    scene = synth.single_wall(20, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(main, "segmenter", FakeSegmenter(scene))
    monkeypatch.setattr(main, "MAX_IMAGE_PIXELS", 100)       # 160x120 = 19200 pixels
    buf = io.BytesIO()
    Image.fromarray(scene.rgb).save(buf, format="JPEG")
    client = TestClient(main.app)
    r = client.post("/segment", files={"image": ("room.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 413


def test_handlers_are_sync_so_the_event_loop_is_never_blocked():
    import inspect
    assert not inspect.iscoroutinefunction(main.segment)
    assert not inspect.iscoroutinefunction(main.analyze_endpoint)


def test_analyze_logs_one_structured_line_and_never_leaks_stats_into_the_json(monkeypatch, capsys):
    scene = synth.single_wall(20, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(main, "segmenter", FakeSegmenter(scene))
    monkeypatch.setattr(main, "geometry", FakeGeometry(scene))
    buf = io.BytesIO()
    Image.fromarray(scene.rgb).save(buf, format="JPEG")
    client = TestClient(main.app)
    r = client.post("/analyze", files={"image": ("room.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200

    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    entry = next(e for e in lines if e.get("ev") == "analyze")
    assert set(entry) == {"ev", "ms_seg", "ms_geo", "ms_fit", "ms_total", "planes",
                          "folds", "fov", "fallback", "w", "h"}
    assert entry["fallback"] == "none" and entry["w"] == 160 and entry["h"] == 120
    assert entry["planes"] == 1

    analysis = json.loads(_parse_multipart(r.content, "wallspace-analysis")["analysis"])
    assert "_stats" not in analysis
    assert set(analysis) == {"version", "analysisSize", "fovDeg", "roomHeightCm",
                             "roomHeightConfidence", "planes", "folds"}


def test_segment_logs_its_own_line(monkeypatch, capsys):
    scene = synth.single_wall(20, 3.2, 2.6, size=(160, 120))

    class MaskSegmenter(FakeSegmenter):
        def wall_mask_png(self, img):
            out = io.BytesIO()
            Image.fromarray((self.scene.labels > 0).astype("uint8") * 255).save(out, format="PNG")
            return out.getvalue()

    monkeypatch.setattr(main, "segmenter", MaskSegmenter(scene))
    buf = io.BytesIO()
    Image.fromarray(scene.rgb).save(buf, format="JPEG")
    client = TestClient(main.app)
    assert client.post("/segment", files={"image": ("room.jpg", buf.getvalue(), "image/jpeg")}).status_code == 200
    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    entry = next(e for e in lines if e.get("ev") == "segment")
    assert set(entry) == {"ev", "ms_total", "w", "h", "bytes"}


def test_health_reports_the_pinned_geometry_revision():
    client = TestClient(main.app)
    body = client.get("/health").json()
    assert body["ok"] is True
    assert body["geometry_model_revision"] == main.GEOMETRY_MODEL_REVISION
    assert len(body["geometry_model_revision"]) == 40
