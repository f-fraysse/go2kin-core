# ids.h5 format (output of the ids stage), schema_version 0.1

## Purpose

The ids stage (association and tracking) writes one `ids.h5` per run. It says which detection of `pose2d.h5` is which person: for every frame of the common timeline and every person, the index of that person's detection in each camera. A row of the person axis is the same person in every frame. The next stage (3D pose) reads it with `pose2d.h5`.

The stage works in this order (`pipeline/ids_stage.py`, methods in `methods/ids_methods.py`):

1. **Duplicates are set aside.** In each camera and frame, two detections whose keypoints nearly coincide are the same person detected twice; the one with the lower mean keypoint score is marked as a duplicate of the other and takes no further part.
2. **Detections are paired, per camera pair.** For each pair of cameras, each detection of one is compared with each detection of the other: their association joints (the pose model's `association_keypoints`) are triangulated from the two views, and the cost of the pair is the mean, over the joints and the two cameras, of the angle at the camera between the ray through the detected joint and the direction to the triangulated joint. A joint that triangulates at or behind either camera is left out of the pair's cost, as a joint scored under `joint_score` is; a pair with fewer than `min_shared_joints` joints left is no pair. A pair that costs more than the threshold (`pair_threshold_rad`) is ruled out. Among the others, detections are paired one to one so that the total amount by which the pairs are under the threshold is as large as possible. This leaves a detection unpaired when no pair is worth it.
3. **Detections linked by accepted pairs are one person** in that frame, if they come from at least two cameras. Where such a group holds two detections of one camera, only the one with the lower mean pair cost is kept.
4. **People are followed from frame to frame.** Each person of a frame continues the track whose last pose (3D association joints) is closest, within `track_distance_m`. Persons and tracks are matched one to one by the same rule as the pairs, with `track_distance_m` as the limit. A track not seen for more than `track_memory_s` is closed.
5. **Very short tracks are removed**: those seen for less than `min_time_seen_s`. The remaining tracks are the persons of the file, ordered by the number of frames in which they are seen.

The parameters and their reasons are in `docs/parameters.md`; the values used are in the run record, `records/ids.json`.

The file does not hold:

- **No 3D points.** The association joints are triangulated to decide the pairs and the tracks, but not kept; the 3D pose is the next stage's output.
- **No identity beyond the row index.** Person 0 is the person seen in the most frames, not a named participant.
- **No participant choice.** Every person seen long enough is kept, bystanders included.
- **No keypoints.** Coordinates stay in `pose2d.h5`; `ids.h5` holds only indices into it.

## Conventions

- **The common timeline.** Common frame 0 is the reference camera's first frame (`sync.json`). Camera c's frame at common frame f is `f + shift[c]`, with `shift = offsets_in_frames(offsets_s, fps)` (`methods/time.py`). The timeline runs from common frame 0 to the last common frame at which any camera still has a frame. Where `f + shift[c]` falls before the start or after the end of camera c's video, `camera_frame[f, c]` is -1 and the camera simply sees no one there. Nothing is truncated to the shortest camera.
- **One frame rate.** All cameras must have the same frame rate (read from `pose2d.h5`); otherwise the stage refuses, naming the rates. `fps` is that rate.
- **Cameras** are keyed by camera ID, in the order of the `cameras` attribute (the order of `pose2d.h5`).
- **Detection indices** are the slots of `pose2d.h5` in that camera's own frame `camera_frame[f, c]`.
- **`pair_cost` is an angle in radians**: the mean of the exact angle between each observed ray and the direction to its triangulated joint (`methods/ids_methods.py`, `pair_costs`; since session 4k, spec_version 0.4 of the stage; before, the reprojection error in normalised image coordinates, which equals the angle only at the image centre). To read it in pixels at the image centre, multiply by the camera's focal length in pixels, from `calibration.json` (the mean of `matrix[0][0]` and `matrix[1][1]`). For example, a cost of 0.004 rad is 7.9 px at the image centre on a camera with a focal length of 1978 px (the 4K regression cameras), and 4.4 px on one of 1103 px (1080p). Away from the centre the same angle spans more pixels.
- **Missing values:** -1 for indices, NaN for costs (data conventions in `CLAUDE.md`). Integers are int32, costs float32.

## Layout

F = frames of the common timeline, P = persons (tracks; may be 0), C = cameras, D = the largest number of detections in any frame of any camera (may be 0).

```
ids.h5
├── attrs   kind = "go2kin.ids"
│           schema_version = "0.1"
│           cameras = ["cam01", "cam02", "cam03", "cam04"]     order of the camera axis
│           fps = 50.0                                         common frame rate (Hz)
├── camera_frame   int32   (F, C)
├── ids            int32   (F, P, C)
├── duplicate_of   int32   (F, C, D)
├── n_pairs        int32   (F, P)
└── pair_cost      float32 (F, P)
```

| Dataset | Type | Shape | Meaning | Missing |
| --- | --- | --- | --- | --- |
| `camera_frame` | int32 | (F, C) | Frame of camera c (in its video and in `pose2d.h5`) at common frame f | -1: that camera has no frame there |
| `ids` | int32 | (F, P, C) | Index of person p's detection in camera c's frame `camera_frame[f, c]` | -1: camera c does not see the person |
| `duplicate_of` | int32 | (F, C, D) | For each detection slot: the index of the detection kept in its place | -1: not marked (also for empty slots) |
| `n_pairs` | int32 | (F, P) | Accepted camera pairs supporting the person in this frame | 0: not seen |
| `pair_cost` | float32 | (F, P) | Mean cost of those pairs, radians | NaN: not seen |

Datasets are chunked along frames and gzip-compressed, as in `pose2d.h5`.

## Rules

The writer (`write_ids`) and the reader (`read_ids`) apply the same checks, so the writer never writes a file the reader would reject. Each broken rule raises a `ValueError` naming the file, the dataset and the entry.

- `camera_frame` is -1 or a frame number, and increases by 1 from one common frame to the next wherever it is not -1: `camera_frame[f, c] - f` is the same for every f where it is not -1.
- Where `camera_frame[f, c]` is -1, every `ids[f, :, c]` is -1 and every `duplicate_of[f, c, :]` is -1.
- Every entry of `ids` and `duplicate_of` is -1 or a detection index from 0 to D - 1.
- In one frame and camera, no detection index appears for two persons.
- A detection marked in `duplicate_of` does not appear in `ids`, and the detection it points to is itself not marked.
- `n_pairs[f, p]` is 0 exactly where `ids[f, p, :]` is all -1; `pair_cost` is NaN exactly there, and a finite cost ≥ 0 elsewhere.
- Persons are ordered by number of frames seen, most first.
- F, P and D may be 0.

A detection that is in no person and not marked is unassigned: seen in one camera only, or in no accepted pair, or in a track removed as too short.

## Reading it

Python, with go2kin-core: the 2D keypoints of person p in camera c at common frame f.

```python
from go2kin_core.formats.ids_formats import read_ids
from go2kin_core.formats.pose2d_formats import read_pose2d

ids = read_ids(run / "ids.h5")
pose2d = read_pose2d(run / "pose2d.h5")
f, p, c = 120, 0, 1
frame = ids.camera_frame[f, c]                 # camera c's own frame, -1 if none
d = ids.ids[f, p, c]                           # detection index, -1 if c does not see p
if frame >= 0 and d >= 0:
    keypoints = pose2d.cameras[ids.cameras[c]].keypoints[frame, d]    # (K, 2), pixels, original image
```

MATLAB reads HDF5 in column-major order, so the dimensions come back reversed (`ids` is C × P × F) and indices start at 1; the values stored are 0-based, so add 1 to a detection index or a frame before using it as a MATLAB index.

```matlab
ids   = h5read('ids.h5', '/ids');                % C x P x F, 0-based values, -1 = none
frame = h5read('ids.h5', '/camera_frame');       % C x F
kp    = h5read('pose2d.h5', '/cam02/keypoints'); % 2 x K x D x F_cam
f = 121; p = 1; c = 2;                           % common frame 120, person 0, cam02 in Python
d = ids(c, p, f); k = frame(c, f);
if d >= 0 && k >= 0
    xy = kp(:, :, d + 1, k + 1);                 % 2 x K
end
```
