import numpy as np
import pytest

from go2kin_core.methods.dlt import (
    build_dlt_rows,
    point_depths,
    project_points,
    reprojection_errors,
    solve_homogeneous,
    triangulate_linear,
)
from tests.methods.synthetic_cameras import square_cameras

_, _, _, _, P = square_cameras()                       # (4, 3, 4) = [R | t]
POINTS = np.array([[0.0, 0.0, 1.0], [0.4, -0.3, 1.6], [-0.5, 0.2, 0.1], [0.3, 0.6, 1.9]])   # (N, 3) metres


def observations(points_3d, projections):
    """Exact normalised image coordinates, (N, C, 2)."""
    return np.stack([project_points(points_3d, p) for p in projections], axis=1)


def test_projection_of_known_points():
    # Camera at the origin looking along +z: (x, y, z) -> (x / z, y / z).
    P0 = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)                     # [R | t]
    X = np.array([[1.0, 2.0, 4.0], [0.0, 0.0, 2.0], [-3.0, 1.5, 3.0]])
    np.testing.assert_allclose(project_points(X, P0), [[0.25, 0.5], [0.0, 0.0], [-1.0, 0.5]])
    # Rotated 90 degrees about z and moved 5 m forward: X_cam = (-y, x, z + 5).
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    P1 = np.concatenate([R, [[0.0], [0.0], [5.0]]], axis=1)
    np.testing.assert_allclose(project_points(np.array([1.0, 2.0, -1.0]), P1), [-0.5, 0.25])
    # Shape (..., 3) -> (..., 2), NaN in NaN out
    out = project_points(np.full((2, 3, 3), np.nan), P1)
    assert out.shape == (2, 3, 2) and np.all(np.isnan(out))


def test_scene_cameras_look_at_the_centre():
    np.testing.assert_allclose(observations(np.array([[0.0, 0.0, 1.0]]), P), 0.0, atol=1e-12)


@pytest.mark.parametrize("n_cameras", [2, 3, 4])
def test_exact_recovery(n_cameras):
    projections = P[:n_cameras]
    X = triangulate_linear(observations(POINTS, projections), np.ones((len(POINTS), n_cameras)), projections)
    assert X.dtype == np.float64
    np.testing.assert_allclose(X, POINTS, atol=1e-10)


def test_exact_recovery_with_unequal_weights():
    w = np.tile([0.3, 1.0, 2.0, 0.7], (len(POINTS), 1))
    np.testing.assert_allclose(triangulate_linear(observations(POINTS, P), w, P), POINTS, atol=1e-10)


def test_build_and_solve_match_triangulate():
    x, w = observations(POINTS, P), np.ones((len(POINTS), 4))
    A = build_dlt_rows(x, w, P)
    assert A.shape == (len(POINTS), 8, 4)
    np.testing.assert_allclose(solve_homogeneous(A), triangulate_linear(x, w, P), atol=1e-12)


def test_view_with_weight_zero_has_no_effect():
    x = observations(POINTS, P)
    w = np.ones((len(POINTS), 4))
    w[:, 2] = 0.0
    reference = triangulate_linear(x[:, [0, 1, 3]], w[:, [0, 1, 3]], P[[0, 1, 3]])
    for bad in (np.nan, 5.0):                          # the unused view's point: missing, or far off
        corrupted = x.copy()
        corrupted[:, 2] = bad
        np.testing.assert_allclose(triangulate_linear(corrupted, w, P), reference, rtol=0, atol=1e-12)
        assert np.all(build_dlt_rows(corrupted, w, P)[:, [2, 6]] == 0.0)


def test_fewer_than_two_views_is_nan():
    x = observations(POINTS, P)
    w = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1]], dtype=float)
    X = triangulate_linear(x, w, P)
    np.testing.assert_allclose(X[[0, 3]], POINTS[[0, 3]], atol=1e-10)
    assert np.all(np.isnan(X[[1, 2]]))


def test_nan_point_counts_as_unused_view():
    x = observations(POINTS, P)
    x[1, 1:] = np.nan                                  # point 1 seen in camera 0 only
    X = triangulate_linear(x, np.ones((len(POINTS), 4)), P)
    assert np.all(np.isnan(X[1]))
    np.testing.assert_allclose(X[[0, 2, 3]], POINTS[[0, 2, 3]], atol=1e-10)


def test_point_depths_are_camera_frame_z():
    _, _, R, t, _ = square_cameras()
    expected = np.einsum("cij,nj->nci", R, POINTS)[..., 2] + t[:, 2]               # (N, C), (R X + t)_z
    np.testing.assert_allclose(point_depths(POINTS, P), expected, atol=1e-12)
    assert np.all(point_depths(POINTS, P) > 0)
    centre = -R[0].T @ t[0]                                                        # camera 0's centre
    behind = centre - 2.0 * R[0, 2]                                                # 2 m behind it, on its axis
    assert point_depths(behind[None], P[:1])[0, 0] == pytest.approx(-2.0)
    assert np.all(np.isnan(point_depths(np.full((1, 3), np.nan), P)))


def test_reprojection_error_zero_for_exact_data():
    x = observations(POINTS, P)
    errors = reprojection_errors(POINTS, x, np.ones((len(POINTS), 4)), P)
    assert errors.shape == (len(POINTS), 4)
    np.testing.assert_allclose(errors, 0.0, atol=1e-12)


def test_reprojection_error_equals_a_known_shift():
    x = observations(POINTS, P)
    shift = np.array([0.003, -0.004])                  # 0.005 in normalised coordinates
    x[2, 1] += shift
    w = np.ones((len(POINTS), 4))
    w[0, 3] = 0.0
    errors = reprojection_errors(POINTS, x, w, P)
    assert errors[2, 1] == pytest.approx(0.005, rel=1e-9)
    assert np.isnan(errors[0, 3])
    mask = np.ones_like(errors, bool)
    mask[2, 1] = mask[0, 3] = False
    np.testing.assert_allclose(errors[mask], 0.0, atol=1e-12)
