# ik.h5 format (output of the ik stage), schema_version 0.1

## Purpose

`ik.h5` holds the joint kinematics of a trial: for each person that was given a scaled model, the model's generalised coordinates in every solved frame, the pose of each of its bodies, and where the solved model puts each keypoint. The `ik` stage (`pipeline/ik_stage.py`) writes it from `pose3d_filt.h5` and one model folder per person (`ik_scale.md`), with OpenSim 4.6. Its run record is `records/ik.json` (`run_record.md`).

The method, in its real order, for each person that has a model:

1. **Checks.** The kinematic binding (parameter `kinematic_binding`) is checked against the pose data (`check_binding_against_pose`: same keypoint set, every keypoint known), and the model folder against the binding (`check_ik_scale_folder`: a completed scaling of this binding's model, unchanged since).
2. **The model as solved.** The scaled model is loaded and changed in memory:
   - every force is removed (the `ForceSet` is emptied). Inverse kinematics does not use forces; the result is bit-identical and the model loads twice as fast (session 9a);
   - the six pelvis coordinates are unclamped (`pelvis_tilt`, `pelvis_list`, `pelvis_rotation`, `pelvis_tx`, `pelvis_ty`, `pelvis_tz`). The model limits the heading to ±90° and the position to a few metres, tuned for gait in a lab;
   - the six shoulder coordinates are unclamped (`arm_flex`, `arm_add`, `arm_rot`, right and left). The model's limits are reached with the arms overhead and then pull the trunk and the pelvis off (session 9b);
   - `pro_sup_r` and `pro_sup_l` are locked at 1.5708 rad. One keypoint on the forearm cannot observe its rotation; left free, the solver uses it to follow wrist noise.

   The patella bodies and their constraints stay. Nothing else changes.
3. **Frames.** A frame is solved when all 20 IK keypoints of the binding have state 1 or 2 in `pose3d_filt.h5`. The solved frames are cut into runs of frames (consecutive frames).
4. **Axes.** The keypoints are turned from the calibration world (Z up) into OpenSim's ground (Y up): (x, y, z) → (x, z, −y).
5. **Solve**, with OpenSim's `InverseKinematicsSolver`:
   - one marker task per IK keypoint, at its weight (`keypoint_weight`, or its entry in `keypoint_weights`; a weight of 0 leaves the keypoint out);
   - one coordinate task: `lumbar_extension` towards 0, at `lumbar_extension_weight`. The three pelvis keypoints are in line, so pelvis tilt and lumbar extension cannot both be found from them; the task picks the solution with a straight lumbar spine;
   - accuracy 1e-5; the model's constraints enforced (constraint weight infinity);
   - the first frame of each run of frames is assembled from the model's default pose; every later frame is tracked from the frame before.
6. **Read**, after each frame: every coordinate, the pose of every body in ground, and the position of each IK keypoint's marker. Poses and positions are turned back into the calibration world; coordinates stay as OpenSim defines them.

A person with no model is left empty. There is no re-solving, no re-seeding and no wrapping of angles. Parameters and fixed values: `docs/parameters.md`.

## Conventions

- **The timeline, the persons and the keypoints are those of `pose3d_filt.h5`.** Frame f and person p here are frame f and person p there; time in seconds is f / `fps`.
- **Units:** radians for rotational coordinates, metres for translational ones and for every position; a coupled coordinate (`knee_angle_r_beta`, `knee_angle_l_beta`, the patellae) is as the model defines it (radians). `coordinate_kinds` says which is which.
- **Frames of reference:** `segment_poses` and `model_keypoints` are in the world frame of `calibration.json` (Z up). `coordinates` are OpenSim's: the pelvis translations and rotations are in OpenSim's ground (Y up).
- **Order:** coordinates and bodies in the model's order (OpenSim's `CoordinateSet` and `BodySet`); keypoints in the order of `pose3d_filt.h5`.
- **Axis order:** frames, persons, then coordinates, bodies or keypoints (data conventions in `CLAUDE.md`).
- **Missing values:** NaN wherever `solved` is 0. Arrays are float32; `solved` and `keypoint_used` are uint8.

## Layout

F = frames, P = persons (may be 0), K = keypoints, all as in `pose3d_filt.h5`; C = coordinates (39), B = bodies (22) of the binding's model.

```text
ik.h5
├── attrs   kind = "go2kin.ik"
│           schema_version = "0.1"
│           fps = 100.0
│           kinematic_binding = "halpe26_rlu2023"
│           keypoint_names   = [26 names]     the keypoint axis, as in pose3d_filt.h5
│           coordinate_names = [39 names]     in the model's order
│           coordinate_kinds = [39 strings]   "rotation" (radians), "translation" (metres) or "coupled" (as the model defines it)
│           body_names       = [22 names]     in the model's order
├── solved            uint8   (F, P)
├── coordinates       float32 (F, P, C)
├── segment_poses     float32 (F, P, B, 4, 4)
├── model_keypoints   float32 (F, P, K, 3)
└── keypoint_used     uint8   (F, P, K)
```

| Dataset | Meaning | Where there is no value |
| --- | --- | --- |
| `solved` | 1 = the frame was solved for the person | 0: the person has no model, or the frame lacks an IK keypoint |
| `coordinates` | The model's generalised coordinates, as OpenSim defines them (the pelvis coordinates are in OpenSim's ground, Y up). Locked coordinates are present and constant. Unclamped ones are not wrapped | NaN where `solved` is 0 |
| `segment_poses` | A 4×4 homogeneous matrix per body: x_world = R · x_body + origin, metres | NaN where `solved` is 0 |
| `model_keypoints` | Position of each IK keypoint on the solved model. The fit error of a keypoint is its distance to the same entry of `pose3d_filt.h5` | NaN where `solved` is 0, and always for the keypoints without a task |
| `keypoint_used` | 1 = the keypoint entered the solve (an IK keypoint with a weight above 0, on a solved frame) | 0 |

Datasets are chunked along frames and gzip-compressed, as the other files.

## Rules

The writer (`write_ik`) and the reader (`read_ik`) apply the same checks (`validate_ik`, `formats/ik_formats.py`), so the writer never writes a file the reader would reject. Each broken rule raises a `ValueError` naming the file, the dataset and the entry.

- `solved` and `keypoint_used` hold only 0 and 1.
- `coordinates` and `segment_poses` are finite exactly where `solved` is 1, and NaN elsewhere.
- Where solved, the last row of every pose is (0, 0, 0, 1) and its rotation is orthonormal to 1e-4 (largest entry of |RᵀR − I|).
- A `model_keypoints` entry is all finite or all NaN; NaN where `solved` is 0; and a keypoint has a value on every solved frame or on none (the keypoints without a task).
- `keypoint_used` is 1 only where the keypoint has a value in `model_keypoints`.
- The four name lists are non-empty, have no repeated name (the kinds excepted) and match the array sizes; every kind is one of the three.
- P may be 0.

The format does not check the file against `pose3d_filt.h5` or the model; the stage's tests do.

## What the reader must know

- **Shoulder and pelvis coordinates are unclamped and not wrapped.** They stay continuous in time and can pass ±180° or 360° (session 9b: `arm_flex_r` from −186.5° to 485.7°). The same arm pose can be written with two different sets of shoulder angles, so shoulder coordinates are not comparable between two solutions; `segment_poses` is the unambiguous record.
- **A straight elbow hides the arm's long-axis rotation.** With an elbow at or near full extension, the shoulder, elbow and wrist keypoints are in line and the rotation of the upper arm about its long axis is not observed. The solver then follows the previous frame and can settle in a wrong arm pose, seen as the elbow held at its 0° limit with large elbow and wrist errors. The run record's `frames_at_a_limit` and keypoint errors show it. The legs are not affected (sessions 9b and 9c).
- **`lumbar_extension` is held near 0 by its task**, so `pelvis_tilt` carries the lean of the whole trunk, and hip flexion is the angle of the thigh to the trunk.
- **On exact synthetic data the stage returns body poses to about 2 mm and 1°** (the tests' known answer: a walk with a turn and one arm raised past 120°). At the accuracy of 1e-5 the solver stops at a fit of about 0.8 mm, which leaves about 1° in weakly constrained directions (hip rotation, pelvis heading, lumbar rotation), and near `arm_add` = ±90° only the combination of `arm_flex` and `arm_rot` is determined.

## What the file does not hold

No velocities, no forces, no parameter values (they are in the run record), no model (the scaled models are frozen in the run folder's `inputs/models/person<p>/`).

## The OpenSim files (`ik_opensim/`)

For each person solved the stage also writes, in the run folder's `ik_opensim/` folder:

- `ik_opensim_person<p>.mot`: the coordinates as OpenSim's motion file, in the layout of its IK tool: rotational coordinates in degrees, translations in metres, coupled coordinates in radians (the header says `inDegrees=yes`, as the IK tool writes it). One row per solved frame, time = frame / `fps`;
- `ik_opensim_person<p>.osim`: the model as solved, with the run-time changes of step 2 written in.

They exist only so that a run opens in the OpenSim GUI, and they share a name so that they are seen as a pair: load the motion on this model, not on the scaled model of `inputs/models/`, which still has the limits that the GUI would apply. `ik.h5` is the stage's output; nothing in the core reads these two files. Both are listed in the record's `outputs` with their SHA-256. The folder is removed with `ik.h5` whenever the stage reruns, so it never holds a file of an earlier run.

## Reading it

Python, with go2kin-core:

```python
import numpy as np
from go2kin_core.formats.ik_formats import read_ik
from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt

ik = read_ik(run / "ik.h5")
p = 0
c = ik.coordinate_names.index("knee_angle_r")
knee_deg = np.degrees(ik.coordinates[:, p, c])            # (F,), degrees, NaN where not solved

b = ik.body_names.index("femur_r")
pose = ik.segment_poses[400, p, b]                        # 4 x 4, calibration world, metres
R, origin = pose[:3, :3], pose[:3, 3]                     # x_world = R @ x_body + origin

# Fit error per frame: RMS over the keypoints with a task of the distance to pose3d_filt.h5.
filt = read_pose3d_filt(run / "pose3d_filt.h5")
d = np.linalg.norm(filt.points[:, p].astype(np.float64) - ik.model_keypoints[:, p], axis=-1)   # (F, K), NaN where none
with np.errstate(invalid="ignore"):
    fit = np.sqrt(np.nanmean(d ** 2, axis=1))             # (F,), metres, NaN where not solved
```

MATLAB reads HDF5 in column-major order, so the dimensions come back reversed and indices start at 1.

```matlab
q     = h5read('ik.h5', '/coordinates');        % C x P x F, radians / metres
names = h5readatt('ik.h5', '/', 'coordinate_names');
c = find(strcmp(names, 'knee_angle_r')); p = 1; % person 0 in Python
knee_deg = rad2deg(squeeze(q(c, p, :)));        % F x 1

T = h5read('ik.h5', '/segment_poses');          % 4 x 4 x B x P x F, stored transposed
bodies = h5readatt('ik.h5', '/', 'body_names');
b = find(strcmp(bodies, 'femur_r'));
pose = T(:, :, b, p, 401)';                     % frame 400 in Python; transpose back: x_world = pose * [x; 1]

M = h5read('ik.h5', '/model_keypoints');        % 3 x K x P x F
X = h5read('pose3d_filt.h5', '/points');        % 3 x K x P x F
d = squeeze(sqrt(sum((double(X(:, :, p, :)) - double(M(:, :, p, :))).^2, 1)));   % K x F
fit = sqrt(mean(d.^2, 1, 'omitnan'))';          % F x 1, metres
```
