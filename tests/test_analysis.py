import json

import numpy as np
from PIL import Image

import analysis
from analysis import _py, _size_cm, analyze
from geometry_model import GeometryResult
from measure import Measurement
from tests import synth


class FakeSegmenter:
    def __init__(self, scene):
        self.scene = scene

    def class_scores(self, img):
        H, W = self.scene.labels.shape
        wall = (self.scene.labels > 0).astype(np.float32)
        other = 1 - wall
        return {"wall": wall, "ceiling": np.zeros((H, W), np.float32), "floor": np.zeros((H, W), np.float32), "other": other}, (W, H)


class FakeGeometry:
    available = True

    def __init__(self, scene):
        self.scene = scene

    def run(self, img, short_side):
        s = self.scene
        return GeometryResult(points=s.points, normals=s.normals, valid=s.labels > 0, fov_deg=s.fov_deg, metric=True)


def test_analyze_knee_wall_returns_two_planes_one_fold_and_labels():
    scene = synth.knee_wall_with_slope(size=(160, 120))
    img = Image.fromarray(scene.rgb)
    result, labels = analyze(img, FakeSegmenter(scene), FakeGeometry(scene), extras=(extras := {}))
    assert result["version"] == 1
    assert result["analysisSize"] == {"width": 160, "height": 120}
    assert len(result["planes"]) == 2
    assert len(result["folds"]) == 1
    kinds = {p["kind"] for p in result["planes"]}
    assert kinds == {"wall", "slope"}
    p0 = result["planes"][0]
    assert p0["id"] == 1 and p0["areaRatio"] >= result["planes"][1]["areaRatio"]
    assert all(0 <= x <= 1.06 and -0.06 <= y <= 1.06 for x, y in p0["polygon"])
    assert len(p0["quad"]) == 4
    assert p0["sizeCm"]["width"] > 250
    assert labels.dtype == np.uint8 and labels.shape == (120, 160)
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert (labels == 1).sum() > 0 and (labels == 2).sum() > 0
    # Soft coverage: opaque on every labelled wall pixel (no halo), same shape as labels.
    alpha = extras["alpha"]
    assert alpha.dtype == np.uint8 and alpha.shape == labels.shape
    assert (alpha[labels > 0] == 255).all()


def test_analyze_without_geometry_falls_back_to_bbox_planes():
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    img = Image.fromarray(scene.rgb)

    class NoGeometry:
        available = False

    result, labels = analyze(img, FakeSegmenter(scene), NoGeometry())
    assert len(result["planes"]) == 1
    assert result["planes"][0]["sizeCm"] is None
    assert result["folds"] == []
    assert result["fovDeg"] is None


# --- Controller rulings: regression cover ------------------------------------


class RaisingGeometry:
    """Weights loaded, but the run fails (too few valid pixels / focal recovery)."""

    available = True

    def run(self, img, short_side):
        raise RuntimeError("geometry: only 3 valid pixels (< 2%)")


def wall_floor_wall_scene(size=(160, 120)) -> synth.Scene:
    """Frontal wall + floor + side wall.

    The floor sorts BETWEEN the two walls by image area (0.37 / 0.26 / 0.07), so the
    surviving walls only come out numbered 1..N if the ids are (re)assigned AFTER
    ceiling/floor planes are dropped — otherwise they keep the fitter's 1 and 3.
    """
    back = synth.SynthPlane(1, synth._rect(np.array([-0.6, -0.3, 3.0]), np.array([1.0, 0, 0]),
                                           np.array([0, 1.0, 0]), 2.4, 2.0), (200, 195, 185))
    floor = synth.SynthPlane(2, synth._rect(np.array([0.0, 0.7, 2.6]), np.array([1.0, 0, 0]),
                                            np.array([0, 0, 1.0]), 5.0, 2.4), (120, 100, 80))
    side = synth.SynthPlane(3, synth._rect(np.array([0.6, -0.3, 2.4]), np.array([0, 0, -1.0]),
                                           np.array([0, 1.0, 0]), 1.2, 2.0), (190, 186, 178))
    return synth.render([back, floor, side], size)


def test_analyze_falls_back_to_bbox_when_geometry_run_raises():
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    result, labels = analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), RaisingGeometry())
    assert len(result["planes"]) == 1
    assert result["planes"][0]["sizeCm"] is None
    assert result["planes"][0]["confidence"] == 0.0
    assert result["fovDeg"] is None
    assert result["roomHeightCm"] is None
    assert result["folds"] == []
    assert labels.dtype == np.uint8 and set(np.unique(labels)) <= {0, 1}
    json.dumps(result)


def test_analyze_drops_floor_and_renumbers_remaining_planes_1_to_n():
    scene = wall_floor_wall_scene()
    result, labels = analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), FakeGeometry(scene))

    planes = result["planes"]
    assert [p["kind"] for p in planes] == ["wall", "wall"]           # the floor is gone
    assert [p["id"] for p in planes] == [1, 2]                       # renumbered, not 1 and 3
    assert planes[0]["areaRatio"] >= planes[1]["areaRatio"]
    # No returned plane is the floor (normal along the vertical axis).
    assert all(abs(p["normal"][1]) < 0.5 for p in planes)
    # Labels only ever carry ids the client was given, and the dropped floor's
    # pixels fall back to 0.
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert (labels == 1).sum() > 0 and (labels == 2).sum() > 0
    assert (labels[scene.labels == 2] == 0).all()
    # Folds reference the FINAL ids.
    assert result["folds"] and all({f["a"], f["b"]} <= {1, 2} for f in result["folds"])


def test_py_maps_non_finite_numbers_to_null():
    out = _py({
        "nan": float("nan"),
        "inf": float("-inf"),
        "np": np.float32("inf"),
        "ok": [1, np.float64(2.5), np.int64(3)],
    })
    assert out == {"nan": None, "inf": None, "np": None, "ok": [1, 2.5, 3]}
    assert isinstance(out["ok"][1], float) and isinstance(out["ok"][2], int)
    assert json.dumps(out) == '{"nan": null, "inf": null, "np": null, "ok": [1, 2.5, 3]}'


def test_size_cm_rejects_non_finite_and_out_of_range_measurements():
    assert _size_cm(None) == (None, 0.0)
    assert _size_cm(Measurement(float("inf"), 260.0, 0.9)) == (None, 0.0)
    assert _size_cm(Measurement(320.0, float("nan"), 0.9)) == (None, 0.0)
    assert _size_cm(Measurement(9_000_000.0, 260.0, 0.9)) == (None, 0.0)   # above SIZE_CM_RANGE
    assert _size_cm(Measurement(320.0, 4.0, 0.9)) == (None, 0.0)           # below SIZE_CM_RANGE
    assert _size_cm(Measurement(320.4, 259.6, 0.87)) == ({"width": 320, "height": 260}, 0.87)


def test_absurd_measurement_becomes_null_size_instead_of_crashing(monkeypatch):
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(analysis, "measure_quad",
                        lambda *a, **k: Measurement(float("inf"), 4.2e6, 0.9))
    result, _ = analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), FakeGeometry(scene))
    assert result["planes"] and result["planes"][0]["sizeCm"] is None
    assert result["planes"][0]["confidence"] == 0.0
    body = json.dumps(result)
    assert "NaN" not in body and "Infinity" not in body


class WideFovGeometry(FakeGeometry):
    """Same scene, but the focal recovery reports an implausibly wide lens."""

    def run(self, img, short_side):
        geo = super().run(img, short_side)
        return GeometryResult(points=geo.points, normals=geo.normals, valid=geo.valid,
                              fov_deg=110.0, metric=geo.metric)


class RecordingGeometry(FakeGeometry):
    """Records the `short_side` it was asked for."""

    def __init__(self, scene):
        super().__init__(scene)
        self.short_side = None

    def run(self, img, short_side):
        self.short_side = short_side
        return super().run(img, short_side)


def test_wide_fov_subtracts_a_fixed_penalty_from_every_plane_confidence(monkeypatch):
    # Pin the measurement: a different fov also changes K (and with it the real
    # confidence), so only a fixed one isolates the spec §6 penalty itself.
    monkeypatch.setattr(analysis, "measure_quad", lambda *a, **k: Measurement(320.0, 260.0, 0.9))
    scene = synth.knee_wall_with_slope(size=(160, 120))
    img = Image.fromarray(scene.rgb)
    base, _ = analyze(img, FakeSegmenter(scene), FakeGeometry(scene))
    wide, _ = analyze(img, FakeSegmenter(scene), WideFovGeometry(scene))
    assert wide["fovDeg"] == 110.0
    assert base["fovDeg"] == 70.0
    assert [p["confidence"] for p in base["planes"]] == [0.9] * len(base["planes"])
    assert [p["confidence"] for p in wide["planes"]] == [0.6] * len(wide["planes"])


def test_wide_fov_penalty_never_goes_below_zero(monkeypatch):
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(analysis, "measure_quad", lambda *a, **k: Measurement(320.0, 260.0, 0.1))
    result, _ = analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), WideFovGeometry(scene))
    assert result["planes"][0]["confidence"] == 0.0


def test_geometry_short_side_is_clamped_to_the_analysis_size():
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    geo = RecordingGeometry(scene)
    analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), geo, geometry_short_side=512)
    assert geo.short_side == 120          # min(512, min(160, 120)) -- no wasted geometry pixels


def test_plane_knobs_are_threaded_through_to_the_fitter():
    scene = synth.knee_wall_with_slope(size=(160, 120))
    img = Image.fromarray(scene.rgb)
    both, _ = analyze(img, FakeSegmenter(scene), FakeGeometry(scene))
    assert len(both["planes"]) == 2
    capped, _ = analyze(img, FakeSegmenter(scene), FakeGeometry(scene), plane_max_count=1)
    assert len(capped["planes"]) == 1
    # A min_area above the smaller plane's share drops it from the fit entirely.
    big_only, _ = analyze(img, FakeSegmenter(scene), FakeGeometry(scene), plane_min_area=0.3)
    assert len(big_only["planes"]) == 1


def test_analyze_attaches_private_stats_with_timings_and_fallback_reason():
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    img = Image.fromarray(scene.rgb)

    class NoGeometry:
        available = False

    ok, _ = analyze(img, FakeSegmenter(scene), FakeGeometry(scene))
    assert set(ok["_stats"]) == {"ms_seg", "ms_geo", "ms_fit", "ms_total", "planes",
                                 "folds", "fov", "fallback", "w", "h"}
    assert ok["_stats"]["fallback"] == "none"
    assert ok["_stats"]["planes"] == len(ok["planes"]) == 1
    assert ok["_stats"]["w"] == 160 and ok["_stats"]["h"] == 120
    assert ok["_stats"]["ms_total"] >= ok["_stats"]["ms_seg"] >= 0

    assert analyze(img, FakeSegmenter(scene), NoGeometry())[0]["_stats"]["fallback"] == "no_geometry"
    assert analyze(img, FakeSegmenter(scene), RaisingGeometry())[0]["_stats"]["fallback"] == "geometry_error"


def test_plane_whose_mask_barely_fills_its_hull_is_dropped(monkeypatch):
    """The room4 'wall' whose hull spanned the whole frame at 825x249 cm."""
    scene = synth.single_wall(0, 1.4, 1.1, size=(160, 120))
    frame = np.array([[0.0, 0.0], [160.0, 0.0], [160.0, 120.0], [0.0, 120.0]])
    monkeypatch.setattr(analysis, "polygon_for_plane", lambda *a, **k: frame)
    result, labels = analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), FakeGeometry(scene))
    # The only wall is dropped, so /analyze degrades to the mask bbox -- but the fov
    # estimate survives, because geometry itself ran fine.
    assert result["_stats"]["fallback"] == "no_planes"
    assert result["fovDeg"] == 70.0
    assert result["planes"][0]["sizeCm"] is None


def test_a_well_filled_plane_survives_the_hull_fill_filter():
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    result, _ = analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), FakeGeometry(scene))
    assert len(result["planes"]) == 1 and result["planes"][0]["sizeCm"] is not None


def test_absurd_quad_coordinates_fall_back_to_the_pixel_bbox(monkeypatch):
    """`null` must never appear inside a coordinate pair (the client cannot draw it)."""
    scene = synth.single_wall(0, 3.2, 2.6, size=(160, 120))
    monkeypatch.setattr(analysis, "quad_for_plane",
                        lambda *a, **k: np.array([[float("inf"), 0.0], [1e9, 0.0],
                                                  [1e9, 1e9], [0.0, 1e9]]))
    result, _ = analyze(Image.fromarray(scene.rgb), FakeSegmenter(scene), FakeGeometry(scene))
    p = result["planes"][0]
    assert p["sizeCm"] is None and p["confidence"] == 0.0
    assert len(p["quad"]) == 4
    assert all(isinstance(v, float) and -0.1 <= v <= 1.1 for pt in p["quad"] for v in pt)
    assert "null" not in json.dumps(p["quad"]) and "null" not in json.dumps(p["polygon"])


def test_py_converts_numpy_arrays_to_lists():
    out = _py({"pts": np.array([[1.0, 2.0], [3.0, np.inf]]), "n": np.arange(3)})
    assert out == {"pts": [[1.0, 2.0], [3.0, None]], "n": [0, 1, 2]}
    json.dumps(out)
