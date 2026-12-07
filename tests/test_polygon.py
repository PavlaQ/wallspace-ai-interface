import numpy as np

from planes import fit_planes
from polygon import camera_matrix, homography_plane_to_image, polygon_for_plane, quad_for_plane, rectify_points
from tests import synth


def _gray(scene):
    return scene.rgb.mean(axis=-1).astype(np.float32)


def _iou(poly, mask):
    from PIL import Image, ImageDraw
    H, W = mask.shape
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in poly], fill=255)
    m = np.asarray(im) > 0
    return (m & mask).sum() / max((m | mask).sum(), 1)


def test_frontal_wall_polygon_is_axis_aligned_rectangle():
    scene = synth.single_wall(angle_deg=0, width_m=3.2, height_m=2.6, size=(160, 120))
    K = camera_matrix(scene.fov_deg, 160, 120)
    plane = fit_planes(scene.points, scene.normals, scene.labels > 0)[0]
    poly = polygon_for_plane(plane, _gray(scene), K)
    assert 4 <= len(poly) <= 6
    assert _iou(poly, plane.pixels) > 0.95
    xs, ys = poly[:, 0], poly[:, 1]
    # Every edge is horizontal or vertical (within 1 px over the edge length).
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        assert min(abs(a[0] - b[0]), abs(a[1] - b[1])) < 1.5


def test_angled_wall_polygon_matches_mask_and_quad_has_true_aspect():
    # angle_deg=35 with width_m=3.2, distance_m=3.0 (the original values here) puts
    # the wall's far corners at pixel x~381 in a 200px-wide frame: over half the
    # wall is physically outside the camera's 70deg FOV, so no algorithm can recover
    # its true width from this image (see task-A5-report.md, "Open issue"). These
    # parameters keep the whole wall inside the frame instead (checked below), so
    # the aspect-ratio assertion is actually answerable from the rendered image.
    scene = synth.single_wall(angle_deg=20, width_m=2.4, height_m=2.6, size=(200, 150), distance_m=5.0)
    f = synth.focal_px(scene.fov_deg, 200)
    for c in scene.planes[0].corners:
        u = f * c[0] / c[2] + 100
        v = f * c[1] / c[2] + 75
        assert 0 <= u <= 200 and 0 <= v <= 150, "test scene: wall corner outside the frame"
    K = camera_matrix(scene.fov_deg, 200, 150)
    plane = fit_planes(scene.points, scene.normals, scene.labels > 0)[0]
    poly = polygon_for_plane(plane, _gray(scene), K)
    assert _iou(poly, plane.pixels) > 0.93
    quad = quad_for_plane(plane, poly, K)
    Hm = homography_plane_to_image(plane, K)
    q_m = rectify_points(quad, Hm)
    w = np.linalg.norm(q_m[1] - q_m[0])
    h = np.linalg.norm(q_m[3] - q_m[0])
    assert abs(w / h - 2.4 / 2.6) < 0.06


def test_polygon_snaps_to_image_edge_when_mask_is_off_by_a_few_px():
    scene = synth.single_wall(angle_deg=0, width_m=3.2, height_m=2.6, size=(160, 120))
    K = camera_matrix(scene.fov_deg, 160, 120)
    plane = fit_planes(scene.points, scene.normals, scene.labels > 0)[0]
    # Erode the plane mask by 3 px: a sloppy segmentation. Image edges are still exact.
    eroded = plane.pixels.copy()
    for _ in range(3):
        eroded[1:] &= eroded[:-1]; eroded[:-1] &= eroded[1:]
        eroded[:, 1:] &= eroded[:, :-1]; eroded[:, :-1] &= eroded[:, 1:]
    plane.pixels = eroded
    poly = polygon_for_plane(plane, _gray(scene), K)
    assert _iou(poly, scene.labels == 1) > 0.96


def test_occluded_wall_keeps_outer_straight_edges():
    scene = synth.wall_with_occluder(size=(160, 120))
    K = camera_matrix(scene.fov_deg, 160, 120)
    plane = fit_planes(scene.points, scene.normals, scene.labels == 1)[0]
    poly = polygon_for_plane(plane, _gray(scene), K)
    # Outer polygon covers the sofa too: occlusion is handled by the label mask, not the polygon.
    full_wall = scene.labels == 1
    full_wall |= (scene.labels == 0) & (scene.rgb[..., 0] == 90)  # sofa pixels
    assert _iou(poly, full_wall) > 0.93


def test_corner_scene_produces_finite_right_handed_quads_for_both_walls():
    import warnings
    scene = synth.corner(size=(160, 120))
    K = camera_matrix(scene.fov_deg, 160, 120)
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0)
    assert len(planes) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for p in planes:
            poly = polygon_for_plane(p, _gray(scene), K)
            quad = quad_for_plane(p, poly, K)
            assert np.isfinite(poly).all() and np.isfinite(quad).all()
            assert 4 <= len(poly) <= 12
            # u points image-right, v points image-down, for every plane orientation.
            assert quad[1][0] > quad[0][0] and quad[2][0] > quad[3][0]
            assert quad[3][1] > quad[0][1] and quad[2][1] > quad[1][1]
            assert _iou(poly, p.pixels) > 0.9


def test_vertex_count_is_bounded_for_a_round_mask():
    from planes import Plane
    H, W = 120, 160
    yy, xx = np.mgrid[0:H, 0:W]
    disc = (xx - 80) ** 2 + (yy - 60) ** 2 < 45 ** 2
    plane = Plane(1, np.array([0, 0, -1.0], np.float32), 3.0, disc, float(disc.mean()), 0.0)
    K = camera_matrix(70, W, H)
    gray = np.where(disc, 200.0, 40.0).astype(np.float32)
    poly = polygon_for_plane(plane, gray, K)
    assert 4 <= len(poly) <= 12
    assert _iou(poly, disc) > 0.85


def _segments_intersect(p1, p2, p3, p4):
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1, d2 = cross(p3, p4, p1), cross(p3, p4, p2)
    d3, d4 = cross(p1, p2, p3), cross(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _is_simple(poly):
    n = len(poly)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_intersect(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]):
                return False
    return True


def test_bowed_edge_does_not_shoot_a_vertex_out_of_the_mask():
    """A gently curved wall edge (a door frame bows the mask by a few px) gets split by
    Douglas-Peucker into two long, nearly collinear segments. Both straighten to the same
    rectified direction, so intersecting them is ill-conditioned: the vertex used to land
    hundreds of px away (observed: y = 1.05·H on a real photo). The polygon must stay
    inside the mask's neighbourhood and remain simple."""
    from PIL import Image, ImageDraw
    from planes import Plane
    H, W = 576, 768
    # Pentagon wall (gable shape) whose LEFT edge bows outwards by 6 px in the middle.
    left = [(150 - 6 * np.sin(np.pi * t), 60 + 400 * t) for t in np.linspace(0, 1, 40)]
    outline = [(150, 60), (400, 40), (740, 330), (730, 480), (160, 460)] + left[::-1][1:-1]
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in outline], fill=255)
    mask = np.asarray(im) > 0
    # Oblique plane (as fitted on the real photo): the rectified vertical maps to slightly
    # different image directions at different points, so the two straightened halves are
    # nearly -- not exactly -- parallel and their intersection is a long way off.
    n = np.array([-0.127, 0.107, -0.986], np.float32)
    plane = Plane(1, n / np.linalg.norm(n), 3.0, mask, float(mask.mean()), 0.0)
    K = camera_matrix(57, W, H)
    gray = np.full((H, W), 128.0, np.float32)      # flat: no snapping, pure geometry
    poly = polygon_for_plane(plane, gray, K)
    ys, xs = np.nonzero(mask)
    margin = 0.03 * max(W, H)
    assert poly[:, 0].min() >= xs.min() - margin and poly[:, 0].max() <= xs.max() + 1 + margin
    assert poly[:, 1].min() >= ys.min() - margin and poly[:, 1].max() <= ys.max() + 1 + margin
    assert _is_simple(poly), poly
    assert _iou(poly, mask) > 0.9
    assert 4 <= len(poly) <= 12


def test_row_extremes_hull_matches_full_point_hull_and_is_fast():
    """The convex hull of a pixel set is determined by the leftmost/rightmost pixel of each
    row, so hulling those (≤ 2·H points) must give the same polygon as hulling every pixel —
    and it is what makes `polygon_for_plane` affordable on a 2-vCPU box."""
    import time
    from polygon import _convex_hull, _row_extreme_points
    rng = np.random.default_rng(3)
    H, W = 576, 768
    yy, xx = np.mgrid[0:H, 0:W]
    # Irregular blob: union of three ellipses plus noise holes (holes must not matter).
    mask = (((xx - 300) / 220) ** 2 + ((yy - 300) / 160) ** 2 < 1) | (((xx - 500) / 120) ** 2 + ((yy - 200) / 150) ** 2 < 1) | (((xx - 200) / 90) ** 2 + ((yy - 420) / 100) ** 2 < 1)
    mask &= rng.random((H, W)) > 0.02
    ys, xs = np.nonzero(mask)
    full = _convex_hull(np.stack([xs, ys], 1).astype(np.float64) + 0.5)
    t0 = time.perf_counter()
    pts = _row_extreme_points(mask)
    fast = _convex_hull(pts)
    dt = time.perf_counter() - t0
    assert len(pts) <= 2 * H
    assert set(map(tuple, np.round(fast, 3))) == set(map(tuple, np.round(full, 3)))
    assert dt < 0.05, dt


def test_quad_stretches_a_wall_hidden_behind_furniture_down_to_the_floor():
    """Only the strip above a bed is visible; the quad must still span floor to ceiling."""
    from planes import Plane
    W, H, f = 200, 150, 140.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    mask = np.zeros((H, W), bool)
    mask[40:75, 50:150] = True                       # y = 75 px is eye level: world y in [-1.0, 0]
    wall = Plane(1, np.array([0.0, 0.0, -1.0]), 4.0, mask, float(mask.mean()), 0.0)
    floor = Plane(100, np.array([0.0, -1.0, 0.0]), 1.5, mask, 0.1, 0.0)      # y = +1.5 m
    ceiling = Plane(101, np.array([0.0, 1.0, 0.0]), 1.1, mask, 0.1, 0.0)     # y = -1.1 m
    poly = np.array([[50, 40], [150, 40], [150, 75], [50, 75]], float)
    Hm = homography_plane_to_image(wall, K)
    height = lambda q: float(np.ptp(rectify_points(q, Hm)[:, 1]))
    assert abs(height(quad_for_plane(wall, poly, K)) - 1.0) < 0.02
    assert abs(height(quad_for_plane(wall, poly, K, floor=floor, ceiling=ceiling)) - 2.6) < 0.02
    # A floor fit 6 m below the wall top is not this room's floor: leave the wall alone.
    far = Plane(100, np.array([0.0, -1.0, 0.0]), 5.0, mask, 0.1, 0.0)
    assert abs(height(quad_for_plane(wall, poly, K, floor=far)) - 1.0) < 0.02
