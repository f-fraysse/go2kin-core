"""Tests of the pose3d methods (camera selection for triangulation) on synthetic data with known
answers.

Scene: the four cameras on a square of synthetic_cameras (about 5 m from the centre), exact
normalised observations from project_points, errors added where a test needs them; a ring of
nine cameras for the last tests.
"""

import math

import numpy as np
import pytest

from go2kin_core.methods.camera import normalised_projection_matrix
from go2kin_core.methods.dlt import point_depths, project_points, ray_distances, triangulate_linear
from go2kin_core.methods.pose3d_methods import triangulate_with_selection
from tests.methods.synthetic_cameras import look_at, square_cameras
from tests.methods.synthetic_scene import person, render, scene

_, _, R_CAM, T_CAM, P = square_cameras()                  # P (4, 3, 4) = [R | t]
X0 = np.array([0.2, -0.1, 1.2])                           # a point near the centre, metres
THRESHOLD_M = 0.02                                        # test input: 2 cm
FAR_OFF = 0.1                                             # a gross 2D error, normalised (140 px at f = 1400 px)


def observe(points_3d, projections=P):
    """Exact normalised image coordinates (N, C, 2) of world points (N, 3)."""
    return np.stack([project_points(points_3d, p) for p in projections], axis=1)


def select(points_2d, scores=None, available=None, threshold=THRESHOLD_M, min_cameras_to_solve=3, projections=P):
    """triangulate_with_selection with scores 0.9 and every camera available unless given."""
    N, C = points_2d.shape[:2]
    scores = np.full((N, C), 0.9) if scores is None else scores
    available = np.ones((N, C), bool) if available is None else available
    points_2d = np.where(available[..., None], points_2d, np.nan)
    return triangulate_with_selection(points_2d, scores, available, projections, threshold, min_cameras_to_solve)


def set_mean(points_2d, scores, cameras, projections=P):
    """Mean ray distance of one set of cameras for each point (N,), as the rule computes it."""
    in_set = np.zeros(len(projections), bool)
    in_set[list(cameras)] = True
    X = triangulate_linear(points_2d, np.where(in_set, scores, 0.0), projections)
    return ray_distances(X, points_2d, projections)[:, in_set].mean(axis=1)


def check_format(points_3d, camera_state, residuals, available):
    """The output rules: solved points have >= 2 cameras in state 2, missing points none; residuals
    finite exactly where the point is solved and the camera available."""
    solved = np.all(np.isfinite(points_3d), axis=1)
    assert np.array_equal(solved, np.any(np.isfinite(points_3d), axis=1))
    assert points_3d.dtype == np.float64 and residuals.dtype == np.float64 and camera_state.dtype == np.uint8
    used = camera_state == 2
    assert np.all(used.sum(axis=1)[solved] >= 2) and not np.any(used[~solved])
    assert np.array_equal(camera_state > 0, available)
    assert np.array_equal(np.isfinite(residuals), solved[:, None] & available)


# ---------------------------------------------------------------------------------------------
# The rule on one point, four cameras
# ---------------------------------------------------------------------------------------------

def test_exact_data_uses_all_four_cameras():
    X, state, res = select(observe(X0[None]))
    np.testing.assert_allclose(X[0], X0, atol=1e-10)
    np.testing.assert_array_equal(state, [[2, 2, 2, 2]])
    np.testing.assert_allclose(res, 0.0, atol=1e-10)


def test_one_camera_far_off_is_left_out():
    x = observe(X0[None])
    x[0, 1, 1] += FAR_OFF
    X, state, res = select(x)
    np.testing.assert_array_equal(state, [[2, 1, 2, 2]])
    np.testing.assert_allclose(X[0], X0, atol=1e-10)
    np.testing.assert_allclose(res[0, [0, 2, 3]], 0.0, atol=1e-10)
    assert res[0, 1] == pytest.approx(ray_distances(X0[None], x, P)[0, 1], rel=1e-9)   # the large value
    assert res[0, 1] > 0.3                                                          # about 0.5 m at 5 m


def test_two_wrong_cameras_that_agree_as_a_pair_give_missing_not_a_pair():
    Y = X0 + np.array([0.5, 0.3, 0.2])
    x = observe(X0[None])
    x[0, 2:] = observe(Y[None])[0, 2:]                  # cameras 2 and 3 see another point
    X, state, res = select(x, min_cameras_to_solve=3)
    assert np.all(np.isnan(X)) and np.all(np.isnan(res))
    np.testing.assert_array_equal(state, [[1, 1, 1, 1]])


def test_three_available_one_wrong():
    x = observe(X0[None])
    x[0, 2, 1] += FAR_OFF                               # camera 2 off, across the epipolar lines
    available = np.array([[True, True, True, False]])
    X, state, _ = select(x, available=available, min_cameras_to_solve=3)
    assert np.all(np.isnan(X))                          # 3 available, minimum 3: all 3 or nothing
    np.testing.assert_array_equal(state, [[1, 1, 1, 0]])
    X, state, res = select(x, available=available, min_cameras_to_solve=2)
    np.testing.assert_allclose(X[0], X0, atol=1e-10)    # solved from the 2 that agree
    np.testing.assert_array_equal(state, [[2, 2, 1, 0]])
    assert np.isnan(res[0, 3]) and res[0, 2] > THRESHOLD_M


def test_two_available_with_minimum_three():
    x = observe(X0[None])
    available = np.array([[True, True, False, False]])
    X, state, _ = select(x, available=available, min_cameras_to_solve=3)
    np.testing.assert_allclose(X[0], X0, atol=1e-10)    # exactly 2 available: solved from those 2
    np.testing.assert_array_equal(state, [[2, 2, 0, 0]])
    x[0, 1, 1] += FAR_OFF                               # the same 2, inconsistent
    X, state, res = select(x, available=available, min_cameras_to_solve=3)
    assert np.all(np.isnan(X)) and np.all(np.isnan(res))
    np.testing.assert_array_equal(state, [[1, 1, 0, 0]])


def test_one_or_no_camera_available_is_missing():
    x = observe(np.stack([X0, X0]))
    available = np.array([[False, False, True, False], [False, False, False, False]])
    X, state, res = select(x, available=available)
    assert np.all(np.isnan(X)) and np.all(np.isnan(res))
    np.testing.assert_array_equal(state, [[0, 0, 1, 0], [0, 0, 0, 0]])


def test_infinite_threshold_never_drops_a_camera():
    rng = np.random.default_rng(1)
    points = X0 + rng.uniform(-0.5, 0.5, (6, 3))
    x = observe(points) + rng.normal(0.0, 0.05, (6, 4, 2))          # large errors everywhere
    available = np.array([[1, 1, 1, 1], [1, 1, 1, 0], [0, 1, 1, 0], [1, 0, 1, 1], [1, 0, 0, 0], [1, 1, 0, 1]], bool)
    solved = available.sum(axis=1) >= 2
    X_all = triangulate_linear(x, available * 1.0, P)                  # from all available cameras
    assert np.all(np.where(available[solved], point_depths(X_all[solved], P), 1.0) > 0)   # in front
    X, state, res = select(x, available=available, threshold=math.inf, min_cameras_to_solve=3)
    np.testing.assert_allclose(X[solved], X_all[solved], rtol=0, atol=1e-12)
    assert np.all(np.isfinite(X[solved])) and np.all(np.isnan(X[~solved]))
    np.testing.assert_array_equal(state[solved], np.where(available[solved], 2, 0))
    check_format(X, state, res, available)


def test_point_behind_a_camera_does_not_pass():
    behind = (-R_CAM[1].T @ T_CAM[1]) - 2.0 * R_CAM[1, 2]           # 2 m behind camera 1, on its axis
    depths = point_depths(behind[None], P)[0]
    assert depths[0] > 0 and depths[1] < 0
    x = observe(behind[None])                           # both lines pass exactly through the point
    available = np.array([[True, True, False, False]])
    assert np.allclose(triangulate_linear(x, available * 1.0, P)[0], behind, atol=1e-9)   # residual 0
    for threshold in (THRESHOLD_M, math.inf):
        X, state, _ = select(x, available=available, threshold=threshold)
        assert np.all(np.isnan(X))
        np.testing.assert_array_equal(state, [[1, 1, 0, 0]])


def test_the_test_is_on_the_mean_not_on_each_camera():
    x = observe(X0[None])
    x[0, 3, 1] += 0.004                                 # camera 3 off by about 6 px
    scores = np.full((1, 4), 0.9)
    mean = set_mean(x, scores, (0, 1, 2, 3))[0]
    _, _, res = select(x, threshold=math.inf)
    assert res[0, 3] > 2 * mean                         # camera 3 alone is well above the mean
    threshold = (mean + res[0, 3]) / 2                  # under camera 3's residual, above the mean
    X, state, res = select(x, threshold=threshold)
    np.testing.assert_array_equal(state, [[2, 2, 2, 2]])
    assert res[0, 3] > threshold


def test_lowest_mean_wins_within_a_size():
    x = observe(X0[None])
    x[0, 2, 1] += 0.006                                 # camera 2 off more than camera 3
    x[0, 3, 0] += 0.005
    scores = np.full((1, 4), 0.9)
    means = {s: set_mean(x, scores, s)[0] for s in [(0, 1, 2, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]}
    assert means[(0, 1, 3)] < means[(0, 1, 2)] < means[(0, 1, 2, 3)]
    threshold = (means[(0, 1, 2)] + means[(0, 1, 2, 3)]) / 2         # full set fails; both sets pass
    assert means[(0, 1, 3)] == min(means.values())
    X, state, _ = select(x, threshold=threshold)
    np.testing.assert_array_equal(state, [[2, 2, 1, 2]])           # (0, 1, 3), though (0, 1, 2) comes first
    expected = triangulate_linear(x, np.array([[0.9, 0.9, 0.0, 0.9]]), P)
    np.testing.assert_allclose(X, expected, atol=1e-12)


def test_low_score_pulls_the_point_less():
    x = observe(X0[None])
    x[0, 0, 1] += 0.02                                  # camera 0 off
    errors = {}
    for name, cam0_score in [("low", 0.2), ("unweighted", 1.0), ("high", 5.0)]:
        scores = np.array([[cam0_score, 1.0, 1.0, 1.0]])
        X, state, _ = select(x, scores=scores, threshold=math.inf)
        np.testing.assert_array_equal(state, [[2, 2, 2, 2]])
        errors[name] = np.linalg.norm(X[0] - X0)
    assert errors["low"] < errors["unweighted"] < errors["high"]


# ---------------------------------------------------------------------------------------------
# Whole batches
# ---------------------------------------------------------------------------------------------

def test_threshold_in_metres_whatever_the_resolution():
    # The same scene at twice the resolution (K and pixels doubled) gives the same normalised
    # points, so the same result: this checks the helpers, the function only sees normalised input.
    people = np.stack([person(0.0, 0.0), person(0.6, -0.4, 30.0)])
    out = []
    for s in (1.0, 2.0):
        K, dist, Ps = scene(scale=s)
        _, points, scores, available = render(people, K, dist, Ps, seen_by=[[0, 1, 2, 3], [0, 2, 3]],
                                              noise_px=1.5, seed=3, scale=s)
        C = len(Ps)
        xy = points.transpose(1, 2, 0, 3).reshape(-1, C, 2)                          # (N*K, C, 2)
        sc = scores.transpose(1, 2, 0).reshape(-1, C)
        av = np.broadcast_to(available[:, :, None], scores.shape).transpose(1, 2, 0).reshape(-1, C)
        out.append(triangulate_with_selection(xy, sc, av, Ps, THRESHOLD_M, 3))
    np.testing.assert_array_equal(out[0][1], out[1][1])
    np.testing.assert_allclose(out[0][0], out[1][0], atol=1e-9)
    np.testing.assert_allclose(out[0][2], out[1][2], atol=1e-9)


def random_batch(n, n_cameras, seed, projections=P):
    """Points near the centre, random availability (0 to all cameras), noise, gross errors."""
    rng = np.random.default_rng(seed)
    points = X0 + rng.uniform(-0.6, 0.6, (n, 3))
    x = observe(points, projections) + rng.normal(0.0, 0.001, (n, n_cameras, 2))       # about 1.4 px
    outlier = rng.random((n, n_cameras)) < 0.1
    x[outlier] += rng.choice([-1, 1], size=(outlier.sum(), 2)) * FAR_OFF
    available = rng.random((n, n_cameras)) < 0.75
    scores = rng.uniform(0.3, 1.0, (n, n_cameras))
    return points, x, scores, available


def test_outputs_obey_the_format_rules():
    _, x, scores, available = random_batch(400, 4, seed=5)
    X, state, res = select(x, scores=scores, available=available)
    check_format(X, state, res, available)
    assert 0 < np.isnan(X[:, 0]).sum() < len(X)         # both solved and missing points occur


def test_mixed_batch_equals_one_call_per_point():
    _, x, scores, available = random_batch(300, 4, seed=7)
    available[0] = False                                # make sure 0 and 1 available occur
    available[1] = [False, True, False, False]
    counts = available.sum(axis=1)
    assert set(counts) == {0, 1, 2, 3, 4}
    X, state, res = select(x, scores=scores, available=available)
    for n in range(len(x)):
        Xn, state_n, res_n = select(x[n:n + 1], scores=scores[n:n + 1], available=available[n:n + 1])
        np.testing.assert_array_equal(state_n[0], state[n])
        np.testing.assert_allclose(Xn[0], X[n], rtol=0, atol=1e-12)
        np.testing.assert_allclose(res_n[0], res[n], rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad", ["nan_point", "zero_score"])
def test_available_camera_must_be_usable(bad):
    x = observe(X0[None])
    scores = np.full((1, 4), 0.9)
    if bad == "nan_point":
        x[0, 2] = np.nan
    else:
        scores[0, 2] = 0.0
    with pytest.raises(ValueError, match="available camera"):
        triangulate_with_selection(x, scores, np.ones((1, 4), bool), P, THRESHOLD_M, 3)


@pytest.mark.parametrize("threshold, min_cameras_to_solve",
                         [(0.0, 3), (-1.0, 3), (math.nan, 3), (0.02, 1), (0.02, 2.0)])
def test_invalid_arguments(threshold, min_cameras_to_solve):
    with pytest.raises(ValueError):
        triangulate_with_selection(observe(X0[None]), np.ones((1, 4)), np.ones((1, 4), bool), P, threshold,
                                   min_cameras_to_solve)


# ---------------------------------------------------------------------------------------------
# Nine cameras on a circle
# ---------------------------------------------------------------------------------------------

def ring_projections(n_cameras, radius=5.0, height=1.5, target=(0.0, 0.0, 1.0)):
    """[R | t] (n_cameras, 3, 4) of cameras evenly spaced on a circle, all looking at the target."""
    angles = 2 * np.pi * np.arange(n_cameras) / n_cameras
    return np.array([normalised_projection_matrix(*look_at((radius * np.cos(a), radius * np.sin(a), height), target))
                     for a in angles])


P9 = ring_projections(9)


def test_nine_cameras_exact_and_two_wrong():
    x = observe(X0[None], P9)
    X, state, _ = select(x, projections=P9)
    np.testing.assert_array_equal(state, np.full((1, 9), 2))
    np.testing.assert_allclose(X[0], X0, atol=1e-10)
    x[0, 2, 1] += FAR_OFF
    x[0, 6, 0] -= FAR_OFF
    X, state, _ = select(x, projections=P9)
    np.testing.assert_array_equal(state[0], [2, 2, 1, 2, 2, 2, 1, 2, 2])
    np.testing.assert_allclose(X[0], X0, atol=1e-10)


def test_nine_cameras_batch_leaves_out_the_two_wrong():
    rng = np.random.default_rng(11)
    points = X0 + rng.uniform(-0.6, 0.6, (1000, 3))
    x = observe(points, P9)
    wrong = np.array([rng.choice(9, 2, replace=False) for _ in range(1000)])        # (1000, 2)
    rows = np.arange(1000)[:, None]
    x[rows, wrong, 1] += FAR_OFF
    X, state, _ = select(x, projections=P9)
    expected = np.full((1000, 9), 2)
    expected[rows, wrong] = 1
    np.testing.assert_array_equal(state, expected)
    np.testing.assert_allclose(X, points, atol=1e-9)
