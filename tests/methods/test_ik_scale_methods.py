"""The scaling step's methods on synthetic points with known answers."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from go2kin_core.methods.ik_scale_methods import (
    opensim_to_world,
    pair_distance_statistics,
    pair_distances,
    scale_factors,
    world_to_opensim,
)

# A rigid set of 4 points (metres) and pairs whose lengths are known.
BODY = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.5]])
PAIRS = np.array([[0, 1], [0, 2], [0, 3], [1, 2]])
LENGTHS = np.array([0.3, 0.4, 0.5, 0.5])


def moving_body(n_frames=30, seed=0):
    """The rigid body moving and turning through space: float64 (F, 4, 3)."""
    rng = np.random.default_rng(seed)
    rotations = Rotation.from_rotvec(rng.normal(scale=2.0, size=(n_frames, 3))).as_matrix()   # (F, 3, 3)
    shifts = rng.normal(scale=3.0, size=(n_frames, 1, 3))
    return np.einsum("fij,kj->fki", rotations, BODY) + shifts


def test_rigid_body_moving_gives_exact_distances_and_zero_sd():
    points = moving_body()
    state = np.ones(points.shape[:2], dtype=np.uint8)
    distances = pair_distances(points, state, PAIRS)
    assert distances.shape == (30, 4)
    np.testing.assert_allclose(distances, np.broadcast_to(LENGTHS, (30, 4)), rtol=0, atol=1e-12)
    n, mean, sd = pair_distance_statistics(distances)
    np.testing.assert_array_equal(n, [30, 30, 30, 30])
    np.testing.assert_allclose(mean, LENGTHS, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sd, 0.0, rtol=0, atol=1e-12)


def test_a_missing_keypoint_leaves_out_that_frame_of_its_pairs_only():
    points = moving_body(n_frames=5)
    state = np.ones((5, 4), dtype=np.uint8)
    state[1, 2] = 0                          # keypoint 2 missing in frame 1: pairs (0, 2) and (1, 2)
    state[3, :] = 2                          # interpolated points count
    points[1, 2] = np.nan
    distances = pair_distances(points, state, PAIRS)
    assert np.isnan(distances[1, 1]) and np.isnan(distances[1, 3])
    assert np.all(np.isfinite(distances[1, [0, 2]]))
    assert np.all(np.isfinite(distances[3]))
    n, mean, _ = pair_distance_statistics(distances)
    np.testing.assert_array_equal(n, [5, 4, 5, 4])
    np.testing.assert_allclose(mean, LENGTHS, rtol=0, atol=1e-12)


def test_state_decides_not_the_values():
    """A point with state 0 is left out even if its coordinates are finite."""
    points = moving_body(n_frames=3)
    state = np.ones((3, 4), dtype=np.uint8)
    state[0, 1] = 0
    distances = pair_distances(points, state, PAIRS)
    assert np.isnan(distances[0, 0]) and np.isnan(distances[0, 3]) and np.isfinite(distances[0, 1])


def test_mean_of_distances_not_distance_of_mean_positions():
    # A pair of length 0.4 turning about its midpoint: the mean positions coincide (distance 0).
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    half = 0.2 * np.stack([np.cos(angles), np.sin(angles), np.zeros(8)], axis=-1)   # (F, 3)
    points = np.stack([1.0 + half, 1.0 - half], axis=1)                            # (F, 2, 3)
    assert np.linalg.norm(points[:, 0].mean(axis=0) - points[:, 1].mean(axis=0)) < 1e-12
    n, mean, sd = pair_distance_statistics(pair_distances(points, np.ones((8, 2), np.uint8), [[0, 1]]))
    assert n[0] == 8 and mean[0] == pytest.approx(0.4, abs=1e-12) and sd[0] == pytest.approx(0.0, abs=1e-12)


def test_statistics_known_values_and_sample_sd():
    distances = np.array([[0.30, np.nan, np.nan], [0.32, 0.5, np.nan], [0.34, np.nan, np.nan]])
    n, mean, sd = pair_distance_statistics(distances)
    np.testing.assert_array_equal(n, [3, 1, 0])
    assert mean[0] == pytest.approx(0.32) and mean[1] == 0.5 and np.isnan(mean[2])
    assert sd[0] == pytest.approx(np.std([0.30, 0.32, 0.34], ddof=1))    # n - 1, as session 9a
    assert np.isnan(sd[1]) and np.isnan(sd[2])                           # fewer than 2 frames


def test_ratio_is_measured_over_model_and_factor_is_the_mean_of_its_ratios():
    measured = np.array([0.33, 0.36, 0.20, 0.25])
    model = np.array([0.30, 0.30, 0.25, 0.25])
    ratio, factor = scale_factors(measured, model, [0, 0, 1, 1], 2)
    np.testing.assert_allclose(ratio, [1.1, 1.2, 0.8, 1.0])
    np.testing.assert_allclose(factor, [1.15, 0.9])


def test_a_pair_with_no_frame_is_left_out_and_a_measurement_with_none_has_no_factor():
    measured = np.array([0.33, np.nan, np.nan, np.nan])
    model = np.array([0.30, 0.30, 0.25, 0.25])
    ratio, factor = scale_factors(measured, model, [0, 0, 1, 1], 2)
    assert ratio[0] == pytest.approx(1.1) and np.all(np.isnan(ratio[1:]))
    assert factor[0] == pytest.approx(1.1)                       # the pair without frames is left out
    assert np.isnan(factor[1])                                   # no pair with a frame: no factor


def test_float64_in_and_out():
    points = moving_body(n_frames=4).astype(np.float32)
    distances = pair_distances(points, np.ones((4, 4), np.uint8), PAIRS)
    n, mean, sd = pair_distance_statistics(distances)
    ratio, factor = scale_factors(mean, LENGTHS, [0, 0, 1, 1], 2)
    assert distances.dtype == mean.dtype == sd.dtype == ratio.dtype == factor.dtype == np.float64
    assert n.dtype == np.int64
    assert world_to_opensim(points).dtype == opensim_to_world(points).dtype == np.float64


def test_world_to_opensim_turns_z_up_into_y_up():
    np.testing.assert_array_equal(world_to_opensim([1.0, 2.0, 3.0]), [1.0, 3.0, -2.0])
    np.testing.assert_array_equal(world_to_opensim([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0])   # up stays up
    np.testing.assert_array_equal(opensim_to_world([1.0, 3.0, -2.0]), [1.0, 2.0, 3.0])


def test_rotation_round_trip_is_exact_nan_included():
    points = np.random.default_rng(1).normal(size=(10, 26, 3))
    points[2, 5] = np.nan
    for p in (points, points.astype(np.float32)):
        np.testing.assert_array_equal(opensim_to_world(world_to_opensim(p)), p.astype(np.float64))
        np.testing.assert_array_equal(world_to_opensim(opensim_to_world(p)), p.astype(np.float64))
