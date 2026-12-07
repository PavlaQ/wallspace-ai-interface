import numpy as np
from tests import synth


def test_single_wall_frontal_has_vertical_normal_facing_camera():
    scene = synth.single_wall(angle_deg=0, width_m=3.2, height_m=2.6, size=(160, 120))
    wall = scene.labels == 1
    assert wall.mean() > 0.3
    n = scene.normals[wall].mean(axis=0)
    n /= np.linalg.norm(n)
    # Wall faces the camera: normal points toward -Z.
    assert n[2] < -0.95


def test_single_wall_at_angle_has_rotated_normal():
    scene = synth.single_wall(angle_deg=35, width_m=3.2, height_m=2.6, size=(160, 120))
    wall = scene.labels == 1
    n = scene.normals[wall].mean(axis=0)
    n /= np.linalg.norm(n)
    assert abs(abs(np.degrees(np.arctan2(n[0], -n[2]))) - 35) < 3


def test_knee_wall_with_slope_has_two_planes_and_shared_edge():
    scene = synth.knee_wall_with_slope(size=(160, 120))
    assert set(np.unique(scene.labels)) >= {1, 2}
    n1 = scene.normals[scene.labels == 1].mean(axis=0)
    n2 = scene.normals[scene.labels == 2].mean(axis=0)
    ang = np.degrees(np.arccos(np.clip(np.dot(n1, n2) / np.linalg.norm(n1) / np.linalg.norm(n2), -1, 1)))
    assert 30 < ang < 70


def test_points_project_back_to_pixel_grid():
    scene = synth.single_wall(angle_deg=20, width_m=3.0, height_m=2.6, size=(80, 60))
    f = synth.focal_px(scene.fov_deg, 80)
    ys, xs = np.nonzero(scene.labels)
    p = scene.points[ys, xs]
    u = f * p[:, 0] / p[:, 2] + 80 / 2
    v = f * p[:, 1] / p[:, 2] + 60 / 2
    assert np.abs(u - (xs + 0.5)).max() < 0.51
    assert np.abs(v - (ys + 0.5)).max() < 0.51
