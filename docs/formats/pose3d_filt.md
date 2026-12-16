# pose3d_filt.h5 format (output of the pose3d_filt stage), schema_version 0.1

## Purpose

The pose3d_filt stage (camera gate, gap fill and filter) writes one `pose3d_filt.h5` per run. It holds the 3D points of `pose3d.h5` that were solved from enough cameras, with short gaps filled and the noise from frame to frame low-pass filtered, and it says which samples are measured and which are interpolated. It reads `pose3d.h5` only: its points, its `camera_state` and its camera axis.

Two words used below:

- A **trajectory** is one keypoint of one person over the whole trial, `points[:, p, k]`, gaps included.
- A **fragment** is a set of consecutive frames in which a trajectory has a value. Gaps cut a trajectory into fragments.

The stage works in this order (`pipeline/pose3d_filt_stage.py`, methods in `methods/pose3d_filt_methods.py`):

0. **The camera gate, first, on every point.** The cameras used for a point are those whose `camera_state` is 2 in `pose3d.h5`. The minimum applied is `min(min_cameras_to_keep, number of cameras of the trial)`; the cameras of the trial are the camera axis of `pose3d.h5` (the same as `ids.h5`), not the cameras that saw the person in that frame. A solved point with fewer cameras used than the minimum applied is set missing. With the default of 3, a 4-camera recording loses its points solved from 2 cameras, and a 2-camera recording loses nothing (the minimum applied is 2). With `min_cameras_to_keep` = 2 the gate is off: every solved point has at least 2 cameras. The gate comes before the gap fill and the filter: the filter would spread a fault at a 2-camera point into the neighbouring samples, and the gap fill can replace a short stretch of masked points from points seen by enough cameras. `pose3d.h5` is not changed; it stays the full record of what could be solved.

Then, for each trajectory, the three coordinates handled alike:

1. **Fill short gaps.** A gap is a set of consecutive missing frames between two frames that have a value. A gap of at most `max_gap_frames` frames is filled by linear interpolation between the frame before it and the frame after it. `max_gap_frames` is `max_gap_s` × the frame rate, rounded down (a product within 1e-9 of a whole number counts as that number, so 0.29 s at 100 fps gives 29 frames). Longer gaps stay missing.
2. **Drop short fragments.** After the fill, every fragment shorter than `min_fragment_samples` (10) is set missing. Filled samples count towards a fragment's length. A dropped fragment can contain filled samples; they are dropped with it. No second fill follows.
3. **Filter each remaining fragment alone** with a Butterworth low-pass of order `filter_order` (2) at `cutoff_hz`, run forward and backward (`scipy.signal.butter`, then `scipy.signal.filtfilt` with its default padding), so the filter adds no lag. Each fragment is filtered on its own: no value crosses a gap. `min_fragment_samples` is 10 because `filtfilt`'s default padding needs more than 9 samples for this filter.
4. **Each sample gets a state:** 0 missing, 1 measured (a point of `pose3d.h5` that passed the gate, filtered), 2 interpolated (filled in step 1, then filtered). A point of `pose3d.h5` set missing by the gate and not filled, or dropped in step 2, has state 0. A point that `pose3d.h5` solved from too few cameras can come back as state 2, when it lies in a gap short enough to fill: its value is then the interpolation, not the point of `pose3d.h5`.

`cutoff_hz` is the nominal value of one pass of the filter, not corrected for the second pass: at 12 Hz and 100 fps the -3 dB point of the whole filter is about 9.6 Hz.

The stage does not:

- **remove outliers.** The camera gate looks only at how many cameras a point was solved from, not at its value. A wrong point of `pose3d.h5` that passes the gate is filtered like any other; filtering reduces a spike, it does not remove it.
- **extrapolate.** Nothing is filled before a trajectory's first value or after its last.
- **trim the timeline.** The file has the frames and persons of `pose3d.h5`, even where every point is missing.

The file does not hold:

- **No score, no cameras used and no residuals.** They are in `pose3d.h5`, on the same frames, persons and keypoints.
- **No parameter values.** They are in the run record, `records/pose3d_filt.json`; their reasons are in `docs/parameters.md`.

## Conventions

- **Units and frame:** positions in metres, in the world frame of `calibration.json`, as in `pose3d.h5`.
- **The timeline, the persons and the keypoints are those of `pose3d.h5`.** Frame f, person p and keypoint k here are frame f, person p and keypoint k there. Time in seconds is f / `fps`.
- **Keypoints** are in the order of the `keypoint_names` attribute, the order of `pose3d.h5`.
- **Axis order:** frames, persons, keypoints, coordinates (data conventions in `CLAUDE.md`). No camera axis.
- **Missing values:** NaN for positions, wherever the state is 0. Positions are float32; `state` is uint8.

## Layout

F = frames of the common timeline, P = persons (may be 0), K = keypoints of the pose model; all three as in `pose3d.h5`.

```
pose3d_filt.h5
├── attrs   kind = "go2kin.pose3d_filt"
│           schema_version = "0.1"
│           keypoint_names = ["nose", "left_eye", ...]   order of the keypoint axis, as in pose3d.h5
│           fps = 100.0                                  common frame rate (Hz)
├── points   float32 (F, P, K, 3)
└── state    uint8   (F, P, K)
```

| Dataset | Type | Shape | Meaning | Missing |
| --- | --- | --- | --- | --- |
| `points` | float32 | (F, P, K, 3) | Filtered position of keypoint k of person p in frame f: x, y, z, metres, world frame of `calibration.json` | NaN: state 0 |
| `state` | uint8 | (F, P, K) | 0 = missing (also a point of `pose3d.h5` set missing by the camera gate and not filled); 1 = measured (a point of `pose3d.h5` that passed the gate, filtered); 2 = interpolated (a filled gap, filtered; it may replace points that `pose3d.h5` solved from too few cameras) | — |

Datasets are chunked along frames and gzip-compressed, as in `pose3d.h5`.

## Rules

The writer (`write_pose3d_filt`) and the reader (`read_pose3d_filt`) apply the same checks, so the writer never writes a file the reader would reject. Each broken rule raises a `ValueError` naming the file, the dataset and the entry.

- `state` holds only 0, 1 and 2.
- A point is finite in all three coordinates exactly where its state is 1 or 2, and NaN in all three elsewhere.
- P may be 0.

The format does not check the file against `pose3d.h5` (same frames, persons and keypoints; state 1 only where `pose3d.h5` has a point); the stage's tests do.

## Reading it

Python, with go2kin-core:

```python
import numpy as np
from go2kin_core.formats.pose3d_formats import read_pose3d
from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt

filt = read_pose3d_filt(run / "pose3d_filt.h5")
p, k = 0, filt.keypoint_names.index("left_ankle")
trajectory = filt.points[:, p, k]                       # (F, 3), metres, NaN where missing
time_s = np.arange(filt.n_frames) / filt.fps            # common timeline, seconds
interpolated = filt.state[:, p, k] == 2                 # (F,), samples filled in a gap

# Quality measure: per person and frame, the RMS over the measured keypoints (state 1)
# of the 3D distance between the raw point (pose3d.h5) and the filtered point.
raw = read_pose3d(run / "pose3d.h5").points.astype(np.float64)        # (F, P, K, 3)
measured = filt.state == 1                                            # (F, P, K)
distance = np.linalg.norm(raw - filt.points.astype(np.float64), axis=-1)
n = measured.sum(axis=2)                                              # (F, P)
with np.errstate(invalid="ignore"):                                   # 0 / 0: no keypoint measured
    rms = np.sqrt(np.where(measured, distance ** 2, 0).sum(axis=2) / n)   # (F, P), metres, NaN where n = 0
```

The measure is what the filter removed. It rises at a spike or a step in `pose3d.h5`, but a fast real movement also raises it, so a peak means "look here", not "error". The run record gives its median, 95th percentile and maximum per person (`run_record.md`).

MATLAB reads HDF5 in column-major order, so the dimensions come back reversed (`points` is 3 × K × P × F) and indices start at 1.

```matlab
X     = h5read('pose3d_filt.h5', '/points');      % 3 x K x P x F, metres, NaN = missing
state = h5read('pose3d_filt.h5', '/state');       % K x P x F
names = h5readatt('pose3d_filt.h5', '/', 'keypoint_names');
k = find(strcmp(names, 'left_ankle')); p = 1;     % person 0 in Python
trajectory   = reshape(X(:, k, p, :), 3, [])';    % F x 3
interpolated = squeeze(state(k, p, :)) == 2;      % F x 1

raw = h5read('pose3d.h5', '/points');             % 3 x K x P x F
measured = state == 1;                            % K x P x F
d = reshape(sqrt(sum((double(raw) - double(X)).^2, 1)), size(measured));   % K x P x F
d(~measured) = 0;
rms = squeeze(sqrt(sum(d.^2, 1) ./ sum(measured, 1)));   % P x F, metres, NaN where none measured
```
