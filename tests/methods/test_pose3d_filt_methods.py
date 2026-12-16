"""The pose3d_filt method on synthetic trajectories with known answers."""

import numpy as np
import pytest
from scipy import signal

from go2kin_core.methods.pose3d_filt_methods import (
    INTERPOLATED,
    MEASURED,
    MISSING,
    below_min_cameras,
    cameras_used,
    drop_short_fragments,
    fill_short_gaps,
    filter_fragments,
    filter_trajectories,
    gate_and_filter_trajectories,
    max_gap_frames,
    min_cameras_applied,
    raw_minus_filtered_rms,
    trajectory_fragments,
)
from go2kin_core.methods.pose3d_methods import AVAILABLE_NOT_USED, NOT_AVAILABLE, USED

FPS, CUTOFF_HZ, ORDER, MIN_SAMPLES = 100.0, 12.0, 2, 10


def line(F, start=(0.1, -0.2, 1.0), step=(0.01, 0.02, -0.005)):
    """A straight line at constant speed, float64 (F, 3), metres."""
    return np.asarray(start) + np.arange(F)[:, None] * np.asarray(step)


def with_gaps(points, *ranges):
    """A copy with the half-open frame ranges set missing."""
    points = points.copy()
    for start, stop in ranges:
        points[start:stop] = np.nan
    return points


def has_value(points):
    return np.all(np.isfinite(points), axis=-1)


def method(points, max_gap_s=0.2, fps=FPS):
    """filter_trajectories on one trajectory (F, 3) -> filtered (F, 3), state (F,), fragments dropped."""
    filtered, state, dropped = filter_trajectories(points[:, None, None], fps, max_gap_s, CUTOFF_HZ, ORDER,
                                                   MIN_SAMPLES)
    return filtered[:, 0, 0], state[:, 0, 0], int(dropped[0])


# --- fragments and the gap length -----------------------------------------------------------------

def test_trajectory_fragments():
    assert trajectory_fragments(np.array([0, 1, 1, 0, 0, 1, 0, 1], dtype=bool)) == [(1, 3), (5, 6), (7, 8)]
    assert trajectory_fragments(np.ones(4, dtype=bool)) == [(0, 4)]
    assert trajectory_fragments(np.zeros(4, dtype=bool)) == []
    assert trajectory_fragments(np.zeros(0, dtype=bool)) == []


@pytest.mark.parametrize("max_gap_s, fps, expected", [
    (0.2, 50.0, 10), (0.2, 100.0, 20), (0.29, 100.0, 29), (0.0, 100.0, 0), (0.205, 100.0, 20), (0.019, 100.0, 1),
])
def test_max_gap_frames(max_gap_s, fps, expected):
    assert max_gap_frames(max_gap_s, fps) == expected
    assert isinstance(max_gap_frames(max_gap_s, fps), int)


def test_029_s_at_100_fps_is_29_frames_although_the_float_product_is_below_29():
    assert 0.29 * 100.0 < 29                             # what a plain floor would get wrong
    assert max_gap_frames(0.29, 100.0) == 29


# --- step 1: fill short gaps ----------------------------------------------------------------------

def test_a_straight_line_with_a_gap_is_filled_exactly():
    truth = line(30)
    filled, was_filled = fill_short_gaps(with_gaps(truth, (10, 15)), max_gap_frames=5)
    np.testing.assert_allclose(filled, truth, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(was_filled, np.isin(np.arange(30), range(10, 15)))


@pytest.mark.parametrize("gap, is_filled", [(20, True), (21, False)])
def test_a_gap_of_max_gap_frames_is_filled_and_one_frame_longer_is_not(gap, is_filled):
    max_gap = max_gap_frames(0.2, FPS)                                        # 20 frames
    points = with_gaps(line(60), (20, 20 + gap))
    filled, was_filled = fill_short_gaps(points, max_gap)
    assert was_filled.sum() == (gap if is_filled else 0)
    assert has_value(filled[20:20 + gap]).all() == is_filled


def test_nothing_is_filled_before_the_first_or_after_the_last_value():
    points = with_gaps(line(30), (0, 3), (12, 14), (27, 30))
    filled, was_filled = fill_short_gaps(points, max_gap_frames=5)
    assert np.isnan(filled[:3]).all() and np.isnan(filled[27:]).all()
    np.testing.assert_array_equal(np.flatnonzero(was_filled), [12, 13])


def test_max_gap_s_0_fills_nothing():
    points = with_gaps(line(30), (10, 11))
    _, state, _ = method(points, max_gap_s=0.0)
    assert state[10] == MISSING and not np.any(state == INTERPOLATED)


# --- step 2: drop short fragments -----------------------------------------------------------------

@pytest.mark.parametrize("length, kept", [(9, False), (10, True)])
def test_a_fragment_of_9_is_dropped_and_one_of_10_is_kept(length, kept):
    points = with_gaps(line(60), (0, 20), (20 + length, 60))
    filtered, state, dropped = method(points)
    assert np.all(state[20:20 + length] == (MEASURED if kept else MISSING))
    assert has_value(filtered[20:20 + length]).all() == kept
    assert dropped == (0 if kept else 1)


def test_two_fragments_of_6_joined_by_a_filled_gap_are_kept():
    points = with_gaps(line(60), (0, 20), (26, 28), (34, 60))                 # 6, gap of 2, 6
    _, state, dropped = method(points)
    np.testing.assert_array_equal(state[20:34], [1] * 6 + [2] * 2 + [1] * 6)
    assert dropped == 0


def test_a_dropped_fragment_takes_its_filled_samples_with_it():
    points = with_gaps(line(60), (0, 20), (23, 25), (28, 60))                 # 3, gap of 2, 3: 8 samples
    filled, was_filled = fill_short_gaps(points, 20)
    assert was_filled.sum() == 2
    kept, was_dropped, n = drop_short_fragments(filled, MIN_SAMPLES)
    assert n == 1 and np.flatnonzero(was_dropped).tolist() == list(range(20, 28))
    assert np.isnan(kept).all()
    filtered, state, dropped = method(points)
    assert np.all(state == MISSING) and np.isnan(filtered).all() and dropped == 1


# --- step 3: the filter ---------------------------------------------------------------------------

def test_the_filter_leaves_a_constant_unchanged():
    points = np.tile([0.3, -1.2, 0.9], (50, 1))
    np.testing.assert_allclose(filter_fragments(points, FPS, CUTOFF_HZ, ORDER), points, rtol=0, atol=1e-12)


def test_the_response_to_a_single_sample_peaks_at_0254_at_100_fps():
    points = np.zeros((201, 3))
    points[100] = 1.0
    response = filter_fragments(points, FPS, CUTOFF_HZ, ORDER)
    assert np.argmax(response[:, 0]) == 100
    assert round(float(response[100, 0]), 3) == 0.254


def _gain(frequency_hz, F=1000, middle=slice(200, 800)):
    """Amplitude ratio filtered / raw of a sine, measured away from the ends (RMS over whole periods)."""
    t = np.arange(F) / FPS
    x = np.sin(2 * np.pi * frequency_hz * t)
    points = np.stack([x, 2 * x, -x], axis=1)                                 # each coordinate alike
    y = filter_fragments(points, FPS, CUTOFF_HZ, ORDER)
    gains = np.sqrt(np.mean(y[middle] ** 2, axis=0) / np.mean(points[middle] ** 2, axis=0))
    np.testing.assert_allclose(gains, gains[0], rtol=1e-9)
    return gains[0]


def test_a_12_hz_sine_keeps_half_its_amplitude_and_a_1_hz_sine_more_than_99_percent():
    gain_12 = _gain(12.0)
    assert round(20 * np.log10(gain_12), 1) == -6.0
    assert gain_12 == pytest.approx(0.5, abs=2e-3)
    assert _gain(1.0) > 0.99


def test_each_fragment_is_filtered_alone():
    rng = np.random.default_rng(7)
    points = with_gaps(rng.normal(size=(80, 3)), (30, 55))                    # fragments 0-29 and 55-79
    changed = points.copy()
    changed[55:] += rng.normal(size=(25, 3))
    a = filter_fragments(points, FPS, CUTOFF_HZ, ORDER)
    b = filter_fragments(changed, FPS, CUTOFF_HZ, ORDER)
    np.testing.assert_array_equal(a[:30], b[:30])
    assert not np.allclose(a[55:], b[55:])
    np.testing.assert_array_equal(a[:30], signal.filtfilt(*signal.butter(ORDER, CUTOFF_HZ / (FPS / 2)),
                                                          points[:30], axis=0))


def test_filtfilt_refuses_a_fragment_of_9_with_this_filter():
    b, a = signal.butter(ORDER, CUTOFF_HZ / (FPS / 2))
    with pytest.raises(ValueError):
        signal.filtfilt(b, a, np.zeros((9, 3)), axis=0)
    signal.filtfilt(b, a, np.zeros((10, 3)), axis=0)


@pytest.mark.parametrize("cutoff_hz", [0.0, 50.0, 60.0])
def test_a_cutoff_outside_0_to_half_the_frame_rate_is_refused(cutoff_hz):
    with pytest.raises(ValueError, match="cutoff_hz"):
        filter_fragments(line(20), FPS, cutoff_hz, ORDER)


# --- step 4: the state ----------------------------------------------------------------------------

def test_state_and_finite_points():
    raw = with_gaps(line(80), (0, 2), (12, 15), (30, 55), (60, 62), (66, 80))
    # fragments: 2-11, gap 3 (filled), 15-29, gap 25 (stays), 55-59, gap 2 (filled), 62-65: 4 + 2 + 5 = 11 kept
    filtered, state, dropped = method(raw)
    expected = np.zeros(80, dtype=np.uint8)
    expected[2:30] = MEASURED
    expected[12:15] = INTERPOLATED
    expected[55:66] = MEASURED
    expected[60:62] = INTERPOLATED
    np.testing.assert_array_equal(state, expected)
    np.testing.assert_array_equal(has_value(filtered), state > 0)
    assert np.isnan(filtered[state == 0]).all() and dropped == 0
    assert state.dtype == np.uint8 and filtered.dtype == np.float64


def test_a_partly_nan_point_is_refused():
    points = line(20)
    points[5, 1] = np.nan
    with pytest.raises(ValueError, match="partly NaN"):
        method(points)


def test_axes_are_kept_apart():
    """Persons and keypoints with different gaps: each trajectory's state is its own."""
    F, P, K = 40, 2, 3
    points = np.stack([np.stack([line(F, start=(p, k, 1.0)) for k in range(K)], axis=1) for p in range(P)], axis=1)
    points[10:12, 1, 2] = np.nan                                              # filled
    points[:35, 0, 1] = np.nan                                                # 5 samples left: dropped
    filtered, state, dropped = filter_trajectories(points, FPS, 0.2, CUTOFF_HZ, ORDER, MIN_SAMPLES)
    assert filtered.shape == (F, P, K, 3) and state.shape == (F, P, K)
    np.testing.assert_array_equal(dropped, [1, 0])
    assert np.all(state[:, 0, 1] == MISSING)
    np.testing.assert_array_equal(np.flatnonzero(state == INTERPOLATED), np.ravel_multi_index(
        ([10, 11], [1, 1], [2, 2]), (F, P, K)))
    assert np.sum(state == MEASURED) == F * P * K - F - 2


def test_no_person_and_an_all_missing_trajectory():
    filtered, state, dropped = filter_trajectories(np.zeros((30, 0, 4, 3)), FPS, 0.2, CUTOFF_HZ, ORDER, MIN_SAMPLES)
    assert filtered.shape == (30, 0, 4, 3) and state.shape == (30, 0, 4) and dropped.shape == (0,)
    filtered, state, dropped = method(np.full((30, 3), np.nan))
    assert np.isnan(filtered).all() and np.all(state == MISSING) and dropped == 0


# --- the quality measure --------------------------------------------------------------------------

def test_raw_minus_filtered_rms():
    F, P, K = 3, 2, 4
    filtered = np.zeros((F, P, K, 3))
    raw = filtered.copy()
    state = np.full((F, P, K), MEASURED, dtype=np.uint8)
    raw[0, 0, 0] = [0.03, 0.0, 0.04]                                          # 0.05 m off
    raw[0, 0, 1] = [0.0, 0.0, -0.05]                                          # 0.05 m off; keypoints 2, 3 on
    state[1, 0, 3] = INTERPOLATED                                            # interpolated: left out...
    raw[1, 0, 3] = [1.0, 0.0, 0.0]                                            # ...however far off
    raw[1, 0, 0] = [0.0, 0.03, 0.0]
    state[2, 1] = [INTERPOLATED, MISSING, INTERPOLATED, MISSING]              # no keypoint measured
    filtered[2, 1, [1, 3]] = np.nan
    raw[2, 1, [1, 3]] = np.nan
    rms = raw_minus_filtered_rms(raw, filtered, state)
    assert rms.shape == (F, P) and rms.dtype == np.float64
    assert rms[0, 0] == pytest.approx(np.sqrt(2 * 0.05 ** 2 / 4), rel=1e-12)
    assert rms[1, 0] == pytest.approx(np.sqrt(0.03 ** 2 / 3), rel=1e-12)
    assert np.isnan(rms[2, 1])
    np.testing.assert_array_equal(rms[[0, 1], 1], 0.0)
    assert np.isnan(raw_minus_filtered_rms(raw, filtered, np.zeros_like(state))).all()
    assert raw_minus_filtered_rms(np.zeros((5, 0, K, 3)), np.zeros((5, 0, K, 3)),
                                  np.zeros((5, 0, K), dtype=np.uint8)).shape == (5, 0)


# --- step 0: the camera gate ----------------------------------------------------------------------

def camera_state_for(n_used, n_cameras):
    """uint8 (F, P, C, K): the first n_used[f, p, k] cameras used, the others available and not used."""
    n_used = np.asarray(n_used)
    c = np.arange(n_cameras)[None, None, :, None]                             # (1, 1, C, 1)
    return np.where(c < n_used[:, :, None, :], USED, AVAILABLE_NOT_USED).astype(np.uint8)


def gated(points, n_used, n_cameras, min_cameras_to_keep, max_gap_s=0.2):
    """gate_and_filter_trajectories on one trajectory (F, 3) with cameras used n_used (F,)."""
    state_in = camera_state_for(np.asarray(n_used)[:, None, None], n_cameras)
    filtered, state, dropped, masked = gate_and_filter_trajectories(
        points[:, None, None], state_in, FPS, max_gap_s, CUTOFF_HZ, ORDER, MIN_SAMPLES, min_cameras_to_keep)
    return filtered[:, 0, 0], state[:, 0, 0], int(dropped[0]), masked[:, 0, 0]


def test_cameras_used_counts_the_cameras_in_state_2():
    camera_state = np.array([[[[USED, NOT_AVAILABLE, USED],                   # camera 0, keypoints 0-2
                               [USED, AVAILABLE_NOT_USED, USED],              # camera 1
                               [AVAILABLE_NOT_USED, NOT_AVAILABLE, USED],     # camera 2
                               [NOT_AVAILABLE, AVAILABLE_NOT_USED, USED]]]], dtype=np.uint8)   # (1, 1, 4, 3)
    n_used = cameras_used(camera_state)
    assert n_used.shape == (1, 1, 3) and n_used.dtype == np.int64
    np.testing.assert_array_equal(n_used[0, 0], [2, 0, 4])


@pytest.mark.parametrize("min_cameras_to_keep, n_cameras, expected", [
    (3, 4, 3), (3, 3, 3), (3, 2, 2), (2, 2, 2), (2, 3, 2), (2, 4, 2), (2, 8, 2), (4, 3, 3),
])
def test_min_cameras_applied(min_cameras_to_keep, n_cameras, expected):
    assert min_cameras_applied(min_cameras_to_keep, n_cameras) == expected
    assert isinstance(min_cameras_applied(min_cameras_to_keep, n_cameras), int)


@pytest.mark.parametrize("min_cameras_to_keep, n_cameras", [(1, 4), (2.0, 4), (True, 4), ("3", 4), (3, 0)])
def test_min_cameras_applied_refuses_bad_values(min_cameras_to_keep, n_cameras):
    with pytest.raises(ValueError):
        min_cameras_applied(min_cameras_to_keep, n_cameras)


def test_below_min_cameras():
    n_used = np.array([0, 2, 3, 4])[:, None, None]                            # missing, 2, 3, 4 cameras
    np.testing.assert_array_equal(below_min_cameras(n_used, 3)[:, 0, 0], [False, True, False, False])
    np.testing.assert_array_equal(below_min_cameras(n_used, 2)[:, 0, 0], [False, False, False, False])


def test_a_2_camera_point_is_masked_at_a_minimum_of_3_and_kept_at_2():
    points = line(40)
    n_used = np.full(40, 3)
    n_used[[0, 1, 2]] = [2, 3, 4]
    n_used[30:] = 0                                                           # missing: not masked
    points[30:] = np.nan
    _, state, _, masked = gated(points, n_used, n_cameras=4, min_cameras_to_keep=3, max_gap_s=0.0)
    np.testing.assert_array_equal(np.flatnonzero(masked), [0])
    assert state[0] == MISSING and np.all(state[1:30] == MEASURED) and np.all(state[30:] == MISSING)
    _, state, _, masked = gated(points, n_used, n_cameras=4, min_cameras_to_keep=2, max_gap_s=0.0)
    assert not masked.any() and np.all(state[:30] == MEASURED)


@pytest.mark.parametrize("length, filled", [(20, True), (21, False)])
def test_a_masked_stretch_of_at_most_max_gap_frames_is_filled_and_a_longer_one_is_not(length, filled):
    max_gap = max_gap_frames(0.2, FPS)                                        # 20 frames
    assert length - max_gap in (0, 1)
    n_used = np.full(80, 3)
    n_used[20:20 + length] = 2                                                # seen by 2 cameras only
    filtered, state, _, masked = gated(line(80), n_used, n_cameras=4, min_cameras_to_keep=3)
    np.testing.assert_array_equal(masked, n_used == 2)
    assert np.all(state[20:20 + length] == (INTERPOLATED if filled else MISSING))
    assert has_value(filtered[20:20 + length]).all() == filled
    assert np.all(state[:20] == MEASURED) and np.all(state[20 + length:] == MEASURED)


def test_masked_points_do_not_count_towards_a_fragment_s_length():
    points = with_gaps(line(60), (0, 20), (32, 60))                           # one fragment: 20-31, 12 samples
    n_used = np.where(has_value(points), 3, 0)
    n_used[29:32] = 2                                                         # its last 3 samples: 2 cameras
    _, state, dropped, masked = gated(points, n_used, n_cameras=4, min_cameras_to_keep=2)
    assert np.all(state[20:32] == MEASURED) and dropped == 0                  # gate off: 12 samples, kept
    _, state, dropped, masked = gated(points, n_used, n_cameras=4, min_cameras_to_keep=3)
    assert masked.sum() == 3 and dropped == 1 and np.all(state == MISSING)    # 9 samples left: dropped


def random_input(seed, F=200, P=2, K=4, n_cameras=4):
    """Points with random gaps and random cameras used (0 where missing, else 2 to n_cameras)."""
    rng = np.random.default_rng(seed)
    points = np.cumsum(rng.normal(scale=0.01, size=(F, P, K, 3)), axis=0)
    missing = rng.random((F, P, K)) < 0.15
    points[missing] = np.nan
    n_used = np.where(missing, 0, rng.integers(2, n_cameras + 1, size=(F, P, K)))
    return points, camera_state_for(n_used, n_cameras), n_used


@pytest.mark.parametrize("n_cameras, min_cameras_to_keep", [(4, 3), (4, 4), (3, 3), (4, 2)])
def test_no_measured_sample_has_fewer_cameras_used_than_the_minimum_applied(n_cameras, min_cameras_to_keep):
    points, camera_state, n_used = random_input(11, n_cameras=n_cameras)
    _, state, _, masked = gate_and_filter_trajectories(points, camera_state, FPS, 0.2, CUTOFF_HZ, ORDER,
                                                       MIN_SAMPLES, min_cameras_to_keep)
    applied = min_cameras_applied(min_cameras_to_keep, n_cameras)
    assert np.all(n_used[state == MEASURED] >= applied)
    np.testing.assert_array_equal(masked, (n_used > 0) & (n_used < applied))
    assert not np.any(masked & (state == MEASURED))


@pytest.mark.parametrize("n_cameras, min_cameras_to_keep", [(4, 2), (2, 3), (2, 2)])
def test_with_the_gate_off_the_output_equals_filter_trajectories_exactly(n_cameras, min_cameras_to_keep):
    points, camera_state, _ = random_input(5, n_cameras=n_cameras)
    filtered, state, dropped, masked = gate_and_filter_trajectories(points, camera_state, FPS, 0.2, CUTOFF_HZ,
                                                                    ORDER, MIN_SAMPLES, min_cameras_to_keep)
    expected = filter_trajectories(points, FPS, 0.2, CUTOFF_HZ, ORDER, MIN_SAMPLES)
    assert not masked.any()
    np.testing.assert_array_equal(filtered, expected[0])                     # NaN where NaN, else bit for bit
    np.testing.assert_array_equal(state, expected[1])
    np.testing.assert_array_equal(dropped, expected[2])


def test_points_and_camera_state_that_disagree_are_refused():
    points = line(20)[:, None, None]
    camera_state = camera_state_for(np.full((20, 1, 1), 3), 4)
    camera_state[5, 0, :, 0] = AVAILABLE_NOT_USED                            # a solved point with no camera used
    with pytest.raises(ValueError, match="disagree"):
        gate_and_filter_trajectories(points, camera_state, FPS, 0.2, CUTOFF_HZ, ORDER, MIN_SAMPLES, 3)
    with pytest.raises(ValueError, match="camera_state must have shape"):
        gate_and_filter_trajectories(points, camera_state[:, :, :, :0], FPS, 0.2, CUTOFF_HZ, ORDER, MIN_SAMPLES, 3)
