import numpy as np

from folds import find_folds
from measure import measure_quad, room_height_cm, visible_ratio
from planes import classify_kind, fit_planes
from polygon import camera_matrix, polygon_for_plane, quad_for_plane
from tests import synth


def _prep(scene):
    W, H = scene.labels.shape[1], scene.labels.shape[0]
    K = camera_matrix(scene.fov_deg, W, H)
    gray = scene.rgb.mean(axis=-1).astype(np.float32)
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0)
    quads = {p.id: quad_for_plane(p, polygon_for_plane(p, gray, K), K) for p in planes}
    return K, planes, quads


def test_knee_wall_and_slope_fold_top_to_bottom():
    scene = synth.knee_wall_with_slope(size=(160, 120))
    K, planes, quads = _prep(scene)
    folds = find_folds(planes, K, quads)
    assert len(folds) == 1
    f = folds[0]
    kinds = {p.id: classify_kind(p) for p in planes}
    wall_id = next(i for i, k in kinds.items() if k == "wall")
    if f.a == wall_id:
        assert (f.side_a, f.side_b) == ("top", "bottom")
    else:
        assert (f.side_a, f.side_b) == ("bottom", "top")
    # Edge is horizontal-ish in the image for a frontal knee wall.
    dy = abs(f.edge_px[0, 1] - f.edge_px[1, 1])
    dx = abs(f.edge_px[0, 0] - f.edge_px[1, 0])
    assert dx > 4 * dy


def test_corner_fold_is_left_right():
    scene = synth.corner(size=(160, 120))
    K, planes, quads = _prep(scene)
    folds = find_folds(planes, K, quads)
    assert len(folds) == 1
    assert {folds[0].side_a, folds[0].side_b} == {"left", "right"}


def test_measure_single_wall_within_5_percent():
    # angle_deg=30 with width_m=3.2 at the default distance_m=3.0/fov_deg=70 puts part
    # of the (centre-rotated) wall outside a 200x150 frame, so measure_quad reads a
    # cropped width (observed 189.1 cm vs. an expected 320 cm -- not a >5% metric
    # error, but the wall simply isn't fully visible). Use a scene whose corners are
    # confirmed inside the frame instead (see the guard below), per task-A6-brief.md
    # Step 4 watch-out; tolerances are unchanged.
    scene = synth.single_wall(angle_deg=20, width_m=2.4, height_m=2.6, size=(200, 150), distance_m=5.0)
    f = synth.focal_px(scene.fov_deg, 200)
    for c in scene.planes[0].corners:
        u = f * c[0] / c[2] + 100
        v = f * c[1] / c[2] + 75
        assert 0 <= u <= 200 and 0 <= v <= 150
    K, planes, quads = _prep(scene)
    m = measure_quad(planes[0], quads[planes[0].id], K, metric=True)
    assert abs(m.width_cm - 240) < 12
    assert abs(m.height_cm - 260) < 13
    assert m.confidence > 0.6


def test_measure_returns_none_when_not_metric():
    scene = synth.single_wall(angle_deg=0, width_m=3.2, height_m=2.6, size=(160, 120))
    K, planes, quads = _prep(scene)
    assert measure_quad(planes[0], quads[planes[0].id], K, metric=False) is None


def test_visible_ratio_of_cropped_quad():
    q = np.array([[-50, 10], [150, 10], [150, 110], [-50, 110]], float)
    assert abs(visible_ratio(q, 160, 120) - 0.75) < 0.02


def test_room_height_from_floor_and_ceiling_planes():
    # Floor at y=+1.3 and ceiling at y=-1.3 (2.6 m apart) as flat planes.
    from planes import Plane
    H, W = 120, 160
    floor = Plane(1, np.array([0, -1.0, 0], np.float32), 1.3, np.zeros((H, W), bool), 0.2, 0.0)
    ceil = Plane(2, np.array([0, 1.0, 0], np.float32), 1.3, np.zeros((H, W), bool), 0.2, 0.0)
    K = camera_matrix(70, W, H)
    h, conf = room_height_cm([floor, ceil], K, {1: "floor", 2: "ceiling"})
    assert abs(h - 260) < 1
    assert conf > 0.5


def test_no_fold_between_walls_one_metre_apart():
    # Two coplanar-ish but separated walls: no crease must be reported.
    from tests.synth import SynthPlane, _rect, render
    left = SynthPlane(1, _rect(np.array([-1.0, 0, 3.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 2.4, 2.6), (200, 195, 185))
    right = SynthPlane(2, _rect(np.array([1.2, 0, 2.0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), 2.0, 2.6), (190, 186, 178))
    scene = render([left, right], (160, 120))
    K, planes, quads = _prep(scene)
    assert len(planes) == 2
    assert find_folds(planes, K, quads) == []


# --- Controller rulings: regression cover ------------------------------------


def _dilated_prep(scene, px: int = 10):
    """Same as `_prep`, but every plane mask is grown `px` past its true edge.

    That is what real segmentation does: the two masks overlap across the crease, so
    the crease falls strictly INSIDE each plane's own rectified rectangle rather than
    on its border — the case where picking the nearest of all four sides returns a
    side perpendicular to the crease.
    """
    from folds import _dilate
    W, H = scene.labels.shape[1], scene.labels.shape[0]
    K = camera_matrix(scene.fov_deg, W, H)
    gray = scene.rgb.mean(axis=-1).astype(np.float32)
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0)
    for p in planes:
        p.pixels = _dilate(p.pixels, px)
    quads = {p.id: quad_for_plane(p, polygon_for_plane(p, gray, K), K) for p in planes}
    return K, planes, quads


def test_vertical_crease_inside_both_quads_still_yields_left_right():
    scene = synth.corner(size=(160, 120))
    K, planes, quads = _dilated_prep(scene)
    folds = find_folds(planes, K, quads)
    assert len(folds) == 1
    f = folds[0]
    # The crease runs vertically in both plane frames, so neither side may be
    # top/bottom: the client attaches the neighbour along the side it is told.
    assert {f.side_a, f.side_b} <= {"left", "right"}
    assert f.side_a != f.side_b


def test_horizontal_crease_inside_both_quads_still_yields_top_bottom():
    scene = synth.knee_wall_with_slope(size=(160, 120))
    K, planes, quads = _dilated_prep(scene)
    folds = find_folds(planes, K, quads)
    assert len(folds) == 1
    f = folds[0]
    assert {f.side_a, f.side_b} <= {"top", "bottom"}
    assert f.side_a != f.side_b


def test_extent_along_is_zero_for_an_empty_mask():
    from folds import _extent_along
    empty = np.zeros((12, 12), bool)
    assert _extent_along(empty, np.array([0.0, 0.0]), np.array([1.0, 0.0])) == 0.0


def _frontal_plane(W: int, H: int):
    from planes import Plane
    return Plane(1, np.array([0.0, 0.0, -1.0], np.float32), 3.0, np.ones((H, W), bool), 1.0, 0.0)


def test_side_of_quad_follows_the_crease_direction_not_the_nearest_border():
    """The room4_corner.jpg failure, reduced.

    A wide plane with a vertical crease well inside it: the nearest of the four
    rectangle sides is `top` (half the height beats the distance to either vertical
    side), but the crease is parallel to left/right, and that is the side the client
    must attach the neighbouring wall to.
    """
    from folds import _side_of_quad
    W, H = 320, 120
    K = camera_matrix(70, W, H)
    plane = _frontal_plane(W, H)
    quad = np.array([[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]])
    edge = np.array([[130.0, 0.0], [130.0, float(H)]])          # vertical, left of centre
    assert _side_of_quad(plane, K, quad, edge) == "left"
    edge = np.array([[230.0, 0.0], [230.0, float(H)]])          # vertical, right of centre
    assert _side_of_quad(plane, K, quad, edge) == "right"


def test_side_of_quad_returns_top_bottom_for_a_horizontal_crease_in_a_tall_quad():
    from folds import _side_of_quad
    W, H = 120, 320
    K = camera_matrix(70, W, H)
    plane = _frontal_plane(W, H)
    quad = np.array([[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]])
    assert _side_of_quad(plane, K, quad, np.array([[0.0, 130.0], [float(W), 130.0]])) == "top"
    assert _side_of_quad(plane, K, quad, np.array([[0.0, 230.0], [float(W), 230.0]])) == "bottom"

