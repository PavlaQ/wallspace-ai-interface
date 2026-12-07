import numpy as np
import pytest

from geometry_model import GeometryModel, normals_from_points, recover_fov_from_affine_points
from tests import synth


def test_normals_from_points_match_analytic_normals():
    scene = synth.single_wall(angle_deg=30, width_m=3.2, height_m=2.6, size=(160, 120))
    valid = scene.labels > 0
    n = normals_from_points(scene.points, valid)
    inner = valid.copy()
    inner[:2] = inner[-2:] = False
    inner[:, :2] = inner[:, -2:] = False
    dots = np.abs((n[inner] * scene.normals[inner]).sum(axis=1))
    assert np.percentile(dots, 5) > 0.98
    # Oriented toward camera: n·p < 0
    assert ((n[inner] * scene.points[inner]).sum(axis=1) < 0).mean() > 0.99


def test_recover_fov_from_shifted_points():
    scene = synth.corner(size=(160, 120))
    valid = scene.labels > 0
    shifted = scene.points.copy()
    shifted[..., 2] -= 0.7           # unknown z-shift, as an affine-invariant model would return
    fov, fixed = recover_fov_from_affine_points(shifted, valid)
    assert abs(fov - scene.fov_deg) < 3.0
    assert np.abs(fixed[valid][:, 2] - scene.points[valid][:, 2]).mean() < 0.05


def test_model_without_file_is_unavailable():
    m = GeometryModel(path=None)
    assert m.available is False
    with pytest.raises(RuntimeError):
        m.run(None, 512)  # type: ignore[arg-type]


def test_ensure_enough_valid_raises_on_empty_mask():
    from geometry_model import ensure_enough_valid

    ensure_enough_valid(np.ones((10, 10), bool))
    with pytest.raises(RuntimeError):
        ensure_enough_valid(np.zeros((10, 10), bool))
    with pytest.raises(RuntimeError):
        ensure_enough_valid(np.zeros((0, 0), bool))


def test_recover_fov_raises_when_nothing_is_valid():
    pts = np.zeros((20, 20, 3), np.float32)
    with pytest.raises(RuntimeError):
        recover_fov_from_affine_points(pts, np.zeros((20, 20), bool))
