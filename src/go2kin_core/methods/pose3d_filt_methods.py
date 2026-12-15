"""The pose3d_filt stage's methods: fill short gaps, drop the fragments too short to filter, and
low-pass filter each remaining fragment alone (decided by Francois, 15 Dec 2026; sessions 7a and 7b).

Two words, used everywhere:

- trajectory: one keypoint of one person over the whole trial, points[:, p, k], gaps included.
- fragment: a set of consecutive frames in which a trajectory has a value. Gaps cut a trajectory
  into fragments.

For each trajectory, the three coordinates handled alike:

1. Fill short gaps. A gap is a set of consecutive missing frames between two frames that have a
   value. A gap of at most max_gap_frames frames is filled by linear interpolation between the
   frame before it and the frame after it; longer gaps stay missing. Nothing is filled before a
   trajectory's first value or after its last: no extrapolation.
2. Drop short fragments. After the fill, every fragment shorter than min_fragment_samples is set
   missing. Filled samples count towards a fragment's length and are dropped with it. No second
   fill follows.
3. Filter each remaining fragment alone: a Butterworth low-pass of order filter_order at cutoff_hz
   (scipy.signal.butter), run forward and backward (scipy.signal.filtfilt, default padding).
   cutoff_hz is the nominal single-pass value, not corrected for the second pass.
4. State of each sample: 0 missing; 1 measured (a point of the input, filtered); 2 interpolated
   (filled in step 1, then filtered). An input point dropped in step 2 is state 0.

No outlier removal, no extrapolation, no trimming of the timeline. Every parameter is an argument
with no default; the defaults and their reasons live in pipeline/method_parameters.py.
"""

import math

import numpy as np
from scipy import signal

# state values
MISSING, MEASURED, INTERPOLATED = 0, 1, 2

# Unitless; ours: a product max_gap_s x fps within this of a whole number counts as that number, so that
# 0.29 s at 100 fps (28.999999999999996 in float64) gives 29 frames, not 28. Far above the float64
# round-off of such a product (about 1e-14 for values below 100), far below any real fraction of a frame.
WHOLE_NUMBER_TOLERANCE = 1e-9


def _has_value(points):
    """Where a trajectory has a value (ours).

    points  : float64 (F, 3), metres; each point all finite or all NaN
    returns : bool (F,), True where the three coordinates are finite
    """
    finite = np.isfinite(points)                                          # (F, 3)
    has_value = np.all(finite, axis=-1)                                   # (F,)
    partly = np.any(finite, axis=-1) & ~has_value
    if partly.any():
        raise ValueError(f"frame {int(np.flatnonzero(partly)[0])}: a point is partly NaN; "
                         "each point must be all finite or all NaN")
    return has_value


def _check_trajectory(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"a trajectory has shape (F, 3), got {points.shape}")
    return points


def trajectory_fragments(has_value):
    """The fragments of a trajectory: its runs of consecutive frames with a value (ours).

    has_value : bool (F,), True where the trajectory has a value
    returns   : list of (start, stop), half-open frame ranges, in frame order
    """
    padded = np.concatenate([[False], np.asarray(has_value, dtype=bool), [False]]).astype(np.int8)   # (F+2,)
    edges = np.diff(padded)                                                                            # (F+1,)
    starts = np.flatnonzero(edges == 1)                   # first frame of each fragment
    stops = np.flatnonzero(edges == -1)                   # one past its last frame
    return list(zip(starts.tolist(), stops.tolist()))


def max_gap_frames(max_gap_s, fps):
    """Longest gap filled, in frames: floor(max_gap_s x fps), where a product within
    WHOLE_NUMBER_TOLERANCE of a whole number counts as that number (ours).

    max_gap_s : float, seconds, >= 0
    fps       : float, frame rate of the common timeline, Hz, > 0
    returns   : int, frames
    """
    product = max_gap_s * fps
    nearest = round(product)
    if abs(product - nearest) <= WHOLE_NUMBER_TOLERANCE:
        return int(nearest)
    return int(math.floor(product))


def fill_short_gaps(points, max_gap_frames):
    """Step 1: fill every gap of at most max_gap_frames frames by linear interpolation between the
    frame before it and the frame after it (ours). Longer gaps, and the frames before the first
    value and after the last, stay missing.

    points         : float64 (F, 3), metres, NaN where missing
    max_gap_frames : int, longest gap filled, frames (max_gap_frames()); 0 fills nothing
    returns        : filled     float64 (F, 3), metres, NaN where still missing
                     was_filled bool (F,), True where step 1 gave the sample a value
    """
    points = _check_trajectory(points)
    filled = points.copy()
    was_filled = np.zeros(len(points), dtype=bool)
    fragments = trajectory_fragments(_has_value(points))
    for (_, stop), (start, _) in zip(fragments[:-1], fragments[1:]):           # gap = frames stop .. start-1
        if start - stop <= max_gap_frames:
            a, b = points[stop - 1], points[start]                              # (3,), the frames either side
            w = (np.arange(stop, start) - (stop - 1)) / (start - (stop - 1))    # (gap,), in (0, 1)
            filled[stop:start] = a + w[:, None] * (b - a)                       # (gap, 3)
            was_filled[stop:start] = True
    return filled, was_filled


def drop_short_fragments(points, min_fragment_samples):
    """Step 2: set missing every fragment shorter than min_fragment_samples (Francois, session 7a).

    points               : float64 (F, 3), metres, NaN where missing; filled samples count as values
    min_fragment_samples : int, shortest fragment kept, samples
    returns              : kept                float64 (F, 3), metres, NaN where missing
                           was_dropped         bool (F,), True where a value was set missing
                           n_fragments_dropped int
    """
    points = _check_trajectory(points)
    kept = points.copy()
    was_dropped = np.zeros(len(points), dtype=bool)
    n_fragments_dropped = 0
    for start, stop in trajectory_fragments(_has_value(points)):
        if stop - start < min_fragment_samples:
            kept[start:stop] = np.nan
            was_dropped[start:stop] = True
            n_fragments_dropped += 1
    return kept, was_dropped, n_fragments_dropped


def filter_fragments(points, fps, cutoff_hz, filter_order):
    """Step 3: Butterworth low-pass run forward and backward, on each fragment alone
    (scipy.signal.butter and scipy.signal.filtfilt with its default padding).

    The filter of order filter_order has its -3 dB point at cutoff_hz for one pass; run twice, the
    whole filter is of order 2 x filter_order and its -3 dB point is lower (about 9.6 Hz for 12 Hz
    and order 2 at 100 fps). cutoff_hz is not corrected for the second pass.

    points       : float64 (F, 3), metres, NaN where missing; every fragment longer than filtfilt's
                   padding (3 x (filter_order + 1) samples)
    fps          : float, frame rate, Hz
    cutoff_hz    : float, nominal single-pass cut-off, Hz, 0 < cutoff_hz < fps / 2
    filter_order : int, order of the single-pass Butterworth filter
    returns      : float64 (F, 3), metres, NaN where missing
    """
    points = _check_trajectory(points)
    if not 0 < cutoff_hz < fps / 2:
        raise ValueError(f"cutoff_hz must be above 0 and below half the frame rate ({fps / 2} Hz), got {cutoff_hz}")
    b, a = signal.butter(filter_order, cutoff_hz / (fps / 2))                # cut-off over the Nyquist frequency
    filtered = np.full_like(points, np.nan)
    for start, stop in trajectory_fragments(_has_value(points)):
        filtered[start:stop] = signal.filtfilt(b, a, points[start:stop], axis=0)   # (L, 3), each coordinate alone
    return filtered


def filter_trajectories(points, fps, max_gap_s, cutoff_hz, filter_order, min_fragment_samples):
    """The whole method on every trajectory: steps 1 to 4 of the module (decided by Francois,
    15 Dec 2026).

    points               : float (F, P, K, 3), metres, world frame; NaN where missing, each point all
                           finite or all NaN (pose3d.h5 points)
    fps                  : float, frame rate of the common timeline, Hz
    max_gap_s            : float, seconds, >= 0; longest gap filled is max_gap_frames(max_gap_s, fps)
    cutoff_hz            : float, nominal single-pass cut-off, Hz, 0 < cutoff_hz < fps / 2
    filter_order         : int, order of the single-pass Butterworth filter
    min_fragment_samples : int, shortest fragment kept and filtered, samples
    returns              : filtered            float64 (F, P, K, 3), metres; NaN where state is 0
                           state               uint8 (F, P, K), 0 missing, 1 measured, 2 interpolated
                           n_fragments_dropped int64 (P,), fragments set missing in step 2, per person
    """
    points = np.asarray(points, dtype=np.float64)                             # (F, P, K, 3)
    if points.ndim != 4 or points.shape[3] != 3:
        raise ValueError(f"points must have shape (F, P, K, 3), got {points.shape}")
    F, P, K, _ = points.shape
    max_gap = max_gap_frames(max_gap_s, fps)
    filtered = np.full_like(points, np.nan)
    state = np.full((F, P, K), MISSING, dtype=np.uint8)
    n_fragments_dropped = np.zeros(P, dtype=np.int64)
    for p in range(P):
        for k in range(K):
            raw = points[:, p, k]                                              # (F, 3), one trajectory
            measured = _has_value(raw)                                         # (F,)
            filled, was_filled = fill_short_gaps(raw, max_gap)                 # step 1
            kept, _, n_dropped = drop_short_fragments(filled, min_fragment_samples)   # step 2
            n_fragments_dropped[p] += n_dropped
            filtered[:, p, k] = filter_fragments(kept, fps, cutoff_hz, filter_order)  # step 3
            survives = _has_value(kept)                                        # (F,)
            state[survives & measured, p, k] = MEASURED                       # step 4
            state[survives & was_filled, p, k] = INTERPOLATED
    return filtered, state, n_fragments_dropped


def raw_minus_filtered_rms(raw_points, filtered_points, state):
    """Per person and frame: the RMS, over the keypoints measured in that frame (state 1), of the 3D
    distance between the raw and the filtered point (ours; Francois, session 7a). Interpolated
    samples are left out.

    raw_points      : float (F, P, K, 3), metres, the input points (pose3d.h5)
    filtered_points : float (F, P, K, 3), metres, the filtered points (pose3d_filt.h5)
    state           : uint8 (F, P, K), 0 missing, 1 measured, 2 interpolated
    returns         : float64 (F, P), metres; NaN where no keypoint is in state 1
    """
    raw_points = np.asarray(raw_points, dtype=np.float64)
    filtered_points = np.asarray(filtered_points, dtype=np.float64)
    measured = np.asarray(state) == MEASURED                                  # (F, P, K)
    distance = np.linalg.norm(raw_points - filtered_points, axis=-1)          # (F, P, K), NaN where either is missing
    squared = np.where(measured, distance ** 2, 0.0)                          # (F, P, K)
    n_measured = measured.sum(axis=2)                                         # (F, P)
    with np.errstate(invalid="ignore", divide="ignore"):                      # 0 / 0 where no keypoint is measured
        rms = np.sqrt(squared.sum(axis=2) / n_measured)                       # (F, P)
    return np.where(n_measured > 0, rms, np.nan)
