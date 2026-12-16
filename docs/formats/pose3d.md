# pose3d.h5 format (output of the pose3d stage), schema_version 0.1

## Purpose

The pose3d stage (triangulation) writes one `pose3d.h5` per run. It holds the 3D position of every keypoint of every person, in every frame of the common timeline, and says which cameras each position was computed from. It reads `pose2d.h5` (the 2D keypoints), `ids.h5` (which detection is which person) and the run's calibration.

For each person, frame and keypoint (all keypoints of the pose model), the stage works in this order (`pipeline/pose3d_stage.py`, methods in `methods/pose3d_methods.py`):

1. **Which cameras are available.** A camera is available for the point when it sees the person in that frame (`ids.h5`), its keypoint scores at least `keypoint_score`, and the keypoint can be undistorted. The other cameras take no part.
2. **Solve from all of them.** The point is triangulated from every available camera at once (linear triangulation, each camera weighted by its keypoint score).
3. **Test the set.** Each camera sees the point along a ray, the line from the camera through its keypoint. The residual of a camera is the distance, in metres, from the 3D point to that ray. The set passes when the mean residual over its cameras is at most `residual_threshold_m` and the point is in front of every camera of the set.
4. **Try smaller sets.** If the set fails, every set with one camera fewer is solved and tested; among those that pass, the one with the lowest mean residual is kept. If none passes, sets with two cameras fewer are tried, and so on.
5. **Down to a minimum set size**, `min(min_cameras_to_solve, cameras available)`. With the default of 3, a point seen by 4 or more cameras is never solved from only 2: two cameras cannot check each other (an error along the line joining their views goes unseen), three can detect a fault but not say which camera is wrong, four or more can. A point seen by only 2 or 3 cameras can still be solved from all of them, if that set passes.
6. **A point with no passing set is missing**, as is a point with fewer than 2 cameras available.

The `score` of a solved point is the mean keypoint score of the cameras used.

The parameters and their reasons are in `docs/parameters.md`; the values used are in the run record, `records/pose3d.json`.

The file does not hold:

- **No `camera_frame`.** The timeline is that of `ids.h5`; which frame of each camera was used is in its `camera_frame`.
- **Nothing interpolated or filtered.** Each point is computed from its own frame only; a missing point stays missing, and nothing is smoothed.
- **No angle between rays.** No rule on it is applied, and none is stored.
- **No parameter values.** They are in the run record.

## Conventions

- **Units and frame:** positions in metres, in the world frame of `calibration.json` (the calibration's origin and axes). Residuals in metres.
- **The timeline and the persons are those of `ids.h5`.** Frame f of `pose3d.h5` is common frame f of `ids.h5`, and person p is row p of `ids.h5`, the same person in every frame. Common frame 0 is the reference camera's first frame; time in seconds is f / `fps`.
- **Cameras** are in the order of the `cameras` attribute, the order of `ids.h5`.
- **Keypoints** are in the order of the `keypoint_names` attribute, the order of `pose2d.h5`.
- **`score` is on the pose model's own scale**: the mean of the keypoint scores as `pose2d.h5` stores them, which are not clipped to [0, 1].
- **Axis order:** frames, persons, cameras, keypoints, coordinates (data conventions in `CLAUDE.md`).
- **Missing values:** NaN for positions, scores and residuals. Positions, scores and residuals are float32; `camera_state` is uint8.

## Layout

F = frames of the common timeline (as in `ids.h5`), P = persons (the rows of `ids.h5`; may be 0), C = cameras, K = keypoints of the pose model.

```
pose3d.h5
├── attrs   kind = "go2kin.pose3d"
│           schema_version = "0.1"
│           cameras = ["cam01", "cam02", "cam03", "cam04"]   order of the camera axis, as in ids.h5
│           keypoint_names = ["nose", "left_eye", ...]       order of the keypoint axis, as in pose2d.h5
│           fps = 100.0                                      common frame rate (Hz)
├── points         float32 (F, P, K, 3)
├── score          float32 (F, P, K)
├── camera_state   uint8   (F, P, C, K)
└── residual       float32 (F, P, C, K)
```

| Dataset | Type | Shape | Meaning | Missing |
| --- | --- | --- | --- | --- |
| `points` | float32 | (F, P, K, 3) | Position of keypoint k of person p in frame f: x, y, z, metres, world frame of `calibration.json` | NaN: the point is missing |
| `score` | float32 | (F, P, K) | Mean keypoint score of the cameras used | NaN: the point is missing |
| `camera_state` | uint8 | (F, P, C, K) | 0 = camera not available for this point; 1 = available, not used; 2 = used | — |
| `residual` | float32 | (F, P, C, K) | Distance from the point to camera c's ray, metres, for every available camera, used or not | NaN: camera not available, or point missing |

Datasets are chunked along frames and gzip-compressed, as in `pose2d.h5`.

## Rules

The writer (`write_pose3d`) and the reader (`read_pose3d`) apply the same checks, so the writer never writes a file the reader would reject. Each broken rule raises a `ValueError` naming the file, the dataset and the entry.

- `camera_state` holds only 0, 1 and 2.
- A point is either solved (all three coordinates finite) or missing (all three NaN).
- A solved point has at least 2 cameras in state 2. A missing point has none.
- `score` is finite and above 0 exactly where the point is solved, NaN elsewhere. It has no upper bound.
- `residual` is finite exactly where the point is solved and the camera's state is 1 or 2, NaN elsewhere, and is not negative.
- P may be 0.

The format does not check that a person not seen in `ids.h5` has only state 0, nor the minimum number of cameras, which is a parameter; the stage's tests cover both.

## Reading it

Python, with go2kin-core:

```python
import numpy as np
from go2kin_core.formats.pose3d_formats import read_pose3d

pose3d = read_pose3d(run / "pose3d.h5")
p, k = 0, pose3d.keypoint_names.index("left_ankle")
trajectory = pose3d.points[:, p, k]                     # (F, 3), metres, NaN where missing
time_s = np.arange(pose3d.n_frames) / pose3d.fps        # common timeline, seconds

used = (pose3d.camera_state == 2).sum(axis=2)           # (F, P, K), cameras used per point
available = (pose3d.camera_state >= 1).sum(axis=2)      # (F, P, K), cameras available per point

missing = np.isnan(pose3d.points[..., 0])               # (F, P, K)
too_few = missing & (available < 2)                     # fewer than 2 cameras available
no_set_passed = missing & (available >= 2)              # cameras available, but no set passed

in_set = pose3d.camera_state == 2
with np.errstate(invalid="ignore"):                     # 0 / 0 where the point is missing
    tested = np.where(in_set, pose3d.residual, 0).sum(axis=2) / used   # (F, P, K), the mean the rule tested, metres
```

MATLAB reads HDF5 in column-major order, so the dimensions come back reversed (`points` is 3 × K × P × F) and indices start at 1.

```matlab
X     = h5read('pose3d.h5', '/points');          % 3 x K x P x F, metres, NaN = missing
state = h5read('pose3d.h5', '/camera_state');    % K x C x P x F
res   = h5read('pose3d.h5', '/residual');        % K x C x P x F, metres
names = h5readatt('pose3d.h5', '/', 'keypoint_names');
k = find(strcmp(names, 'left_ankle')); p = 1;    % person 0 in Python
trajectory = reshape(X(:, k, p, :), 3, [])';     % F x 3

used      = permute(sum(state == 2, 2), [1 3 4 2]);   % K x P x F
available = permute(sum(state >= 1, 2), [1 3 4 2]);
missing   = permute(isnan(X(1, :, :, :)), [2 3 4 1]); % K x P x F
too_few       = missing & available < 2;
no_set_passed = missing & available >= 2;

r = res; r(state ~= 2) = 0;
tested = permute(sum(r, 2), [1 3 4 2]) ./ double(used);   % K x P x F, NaN where missing
```
