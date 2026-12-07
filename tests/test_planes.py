import numpy as np

from planes import classify_kind, fit_planes, merge_similar
from tests import synth


def _angle(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))


def test_single_wall_yields_one_plane_with_right_normal():
    scene = synth.single_wall(angle_deg=25, width_m=3.2, height_m=2.6, size=(160, 120))
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0)
    assert len(planes) == 1
    assert _angle(planes[0].normal, scene.planes[0].normal) < 3
    assert planes[0].area_ratio > 0.3
    assert classify_kind(planes[0]) == "wall"


def test_knee_wall_and_slope_are_two_planes():
    scene = synth.knee_wall_with_slope(size=(160, 120))
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0)
    assert len(planes) == 2
    kinds = sorted(classify_kind(p) for p in planes)
    assert kinds == ["slope", "wall"]
    # Each fitted plane covers mostly one synthetic label.
    for p in planes:
        labels_here = scene.labels[p.pixels]
        assert (labels_here == np.bincount(labels_here).argmax()).mean() > 0.97


def test_corner_gives_two_walls_at_90_degrees():
    scene = synth.corner(size=(160, 120))
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0)
    assert len(planes) == 2
    assert abs(_angle(planes[0].normal, planes[1].normal) - 90) < 4


def test_occluder_splits_wall_but_merge_rejoins_it():
    scene = synth.wall_with_occluder(size=(160, 120))
    # Simulate a detector that returns two disconnected blobs of the same wall.
    planes = fit_planes(scene.points, scene.normals, scene.labels == 1, min_area=0.005)
    merged = merge_similar(planes)
    assert len(merged) == 1
    assert merged[0].pixels.sum() == (scene.labels == 1).sum()


def test_noise_does_not_create_spurious_planes():
    scene = synth.single_wall(angle_deg=0, width_m=3.2, height_m=2.6, size=(160, 120))
    rng = np.random.default_rng(1)
    noisy = scene.points + rng.normal(0, 0.01, scene.points.shape).astype(np.float32)
    planes = fit_planes(noisy, scene.normals, scene.labels > 0)
    assert len(planes) == 1


def test_classify_kind_floor_ceiling_and_no_nan_on_rounding():
    import warnings
    from planes import Plane
    H, W = 4, 4
    mk = lambda ny: Plane(1, np.array([0.0, ny, 0.0], np.float32), 1.0, np.zeros((H, W), bool), 0.1, 0.0)
    assert classify_kind(mk(-1.0)) == "floor"
    assert classify_kind(mk(1.0)) == "ceiling"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert classify_kind(mk(-1.0000001)) == "floor"


# --- Controller rulings: regression cover ------------------------------------


def test_occluder_split_wall_still_merges_with_the_cross_inlier_test():
    scene = synth.wall_with_occluder(size=(160, 120))
    planes = fit_planes(scene.points, scene.normals, scene.labels == 1, min_area=0.005)
    merged = merge_similar(planes, scene.points)
    assert len(merged) == 1
    assert merged[0].pixels.sum() == (scene.labels == 1).sum()


def test_two_parallel_walls_10cm_apart_are_not_merged():
    """Same normal, offsets 10 cm apart: geometrically distinct walls.

    The old `d`-only test merged anything within 3% of the depth (9 cm at 3 m, and
    more the further away), which is exactly how one wall ended up absorbing another.
    Their pixels are nowhere near each other's plane, so the cross-inlier test keeps
    them apart.
    """
    from tests.synth import SynthPlane, _rect, render
    near = SynthPlane(1, _rect(np.array([-0.9, 0, 3.0]), np.array([1.0, 0, 0]),
                               np.array([0, 1.0, 0]), 1.6, 2.4), (200, 195, 185))
    far = SynthPlane(2, _rect(np.array([0.9, 0, 3.1]), np.array([1.0, 0, 0]),
                              np.array([0, 1.0, 0]), 1.6, 2.4), (190, 186, 178))
    scene = render([near, far], (160, 120))
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0, min_area=0.01)
    assert len(planes) == 2
    assert _angle(planes[0].normal, planes[1].normal) < 1          # parallel: the angle test passes
    assert len(merge_similar(planes, scene.points)) == 2           # ...but the pixels do not overlap
    assert len(merge_similar(planes)) == 2                         # legacy signature still runs


def test_a_sliver_carved_out_of_one_wall_is_merged_back():
    """Two fits of the SAME surface (one a subset of the other) must collapse to one."""
    from planes import Plane
    scene = synth.single_wall(angle_deg=0, width_m=3.2, height_m=2.6, size=(160, 120))
    whole = fit_planes(scene.points, scene.normals, scene.labels > 0)[0]
    sliver_mask = whole.pixels.copy()
    sliver_mask[:, : whole.pixels.shape[1] // 2] = False
    big = Plane(1, whole.normal.copy(), whole.d, whole.pixels & ~sliver_mask,
                float((whole.pixels & ~sliver_mask).mean()), whole.residual_rms)
    # Same surface, fitted 2 degrees off and with a slightly different offset.
    n = np.array([np.sin(np.radians(2)), 0.0, -np.cos(np.radians(2))], np.float32)
    sliver = Plane(2, n, whole.d, sliver_mask, float(sliver_mask.mean()), whole.residual_rms)
    assert len(merge_similar([big, sliver], scene.points)) == 1


def test_near_parallel_walls_with_matching_offsets_are_kept_apart():
    """The room2 over-segmentation case, inverted: `d` agrees, the surfaces do not.

    Two walls meeting at 5 deg share the same closest-to-origin distance to within
    0.04 m, so the old 3%-of-depth `d` test merged them into one plane spanning both.
    Most of each wall's pixels are further than `tol` from the other's plane, so the
    cross-inlier test keeps the two apart.
    """
    from tests.synth import SynthPlane, _rect, render
    right_b = np.array([np.cos(np.radians(5.0)), 0.0, np.sin(np.radians(5.0))])
    a = SynthPlane(1, _rect(np.array([-1.0, 0, 3.0]), np.array([1.0, 0, 0]),
                            np.array([0, 1.0, 0]), 2.0, 2.4), (200, 195, 185))
    b = SynthPlane(2, _rect(np.array([0.0, 0, 3.0]) + right_b, right_b,
                            np.array([0, 1.0, 0]), 2.0, 2.4), (190, 186, 178))
    scene = render([a, b], (200, 150))
    planes = fit_planes(scene.points, scene.normals, scene.labels > 0, min_area=0.01)
    assert len(planes) == 2
    assert abs(planes[0].d - planes[1].d) < 0.03 * abs(planes[0].d)   # the old test would merge
    assert len(merge_similar(planes)) == 1                            # ...and did
    assert len(merge_similar(planes, scene.points)) == 2
