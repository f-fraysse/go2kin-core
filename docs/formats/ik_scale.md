# Model folder of the scaling step (`ik_scale.json`, `model_scaled.osim`, `ik_scale_setup.xml`), schema_version 0.1

## Purpose

A model folder holds the kinematic model of a binding, scaled to one person, and the record of how it was scaled.

- **Written by** `ik_scale_model(run_dir, person, frames, output_dir, subject=None, binding="halpe26_rlu2023")` (`pipeline/ik_scale_step.py`). This is a separate call, not a pipeline stage: `process_trial` does not run it. The caller chooses the folder. The folder is then passed to `process_trial` through `models`, which checks it and freezes its three files in the run folder's `inputs/models/person<p>/`, where the `ik` stage reads them (`run_folder.md`).
- **Read by** the `ik` stage. It calls `check_ik_scale_folder(folder, binding)` (`formats/ik_scale_formats.py`) before it loads the model.

The scaling reads one person's keypoints over a range of frames of a run's `pose3d_filt.h5`. That range is normally a static trial, or a stretch of a trial where the person stands still. One model serves every trial of that person that uses the same binding.

## Conventions

- **Absolute paths** for every argument. The record names files by bare file name only, so a model folder can be moved as a whole.
- **Frames** are common frames of the run (`pose3d_filt.h5`'s frame axis), both ends included.
- **Units:** metres, kilograms; scale factors and ratios are unitless.
- **Never overwritten.** `ik_scale_model` refuses to run if any of the three files already exists in the folder.

## Layout

```
<output_dir>/
├── model_scaled.osim       the scaled model, with the binding's 20 keypoint markers on it
├── ik_scale_setup.xml      the ScaleTool setup that was run, byte for byte as ScaleTool read it
└── ik_scale.json           the record
```

- **`model_scaled.osim`** is written by OpenSim's ScaleTool (opensim 4.6). It is the binding's `.osim`, with these changes:
  - its own markers are replaced by the binding's `markers.xml`;
  - each body is scaled by its measurement's factor, on X, Y and Z alike;
  - its total mass is set to the subject's, when one is given;
  - the model is named after the ScaleTool (`halpe26_rlu2023`).
- **`ik_scale_setup.xml`** is the binding's `scaling_setup.xml` with the run's changes (`write_ik_scale_setup`):
  - one manual `Scale` per body (the factor of the body's measurement, `apply` true);
  - `scaling_order` `manualScale`, and every measurement off;
  - `<mass>` set to the subject's mass, or `-1`;
  - the marker placer off.

  It ran in a temporary folder, which is then removed. Its file names (`model_generic.osim`, the binding's model with the binding's markers, and `model_scaled.osim`) are those of that temporary folder, not of this one.

### ik_scale.json

Kind `go2kin.ik_scale_record`. An example, shortened. The measurements are those of `P01_test_new_sync`, person 0, frames 270 to 290, with no subject; the times and hashes are illustrative.

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.ik_scale_record",
  "spec_version": "0.1",
  "status": "completed",
  "started_at": "2026-12-17T15:02:11+11:00",
  "finished_at": "2026-12-17T15:02:14+11:00",
  "duration_s": 3.1,
  "binding": {"name": "halpe26_rlu2023", "keypoint_set": "HALPE_26"},
  "inputs": {
    "pose3d_filt": {"file": "pose3d_filt.h5", "sha256": "…"},
    "kinematic_model": {"file": "RajagopalLaiUhlrich2023.osim", "sha256": "8f30d0b6…22ec"},
    "markers": {"file": "markers.xml", "sha256": "…"},
    "scaling_setup": {"file": "scaling_setup.xml", "sha256": "…"},
    "subject": null
  },
  "outputs": {
    "model": {"file": "model_scaled.osim", "sha256": "…"},
    "setup": {"file": "ik_scale_setup.xml", "sha256": "…"}
  },
  "person": 0,
  "frames": {"first": 270, "last": 290, "fps": 100.0},
  "fixed": {"pair_distance": {"value": "mean of the per-frame distances, …", "source": "…"}, "…": "…"},
  "measurements": {
    "thigh": {
      "pairs": [
        {"keypoints": ["left_hip", "left_knee"], "frames_used": 21, "measured_m": 0.3528, "sd_m": 0.0118, "model_m": 0.3960, "ratio": 0.8910},
        {"keypoints": ["right_hip", "right_knee"], "frames_used": 21, "measured_m": 0.3754, "sd_m": 0.0060, "model_m": 0.3960, "ratio": 0.9479}
      ],
      "factor": 0.9194,
      "bodies": ["femur_r", "patella_r", "femur_l", "patella_l"]
    },
    "…": "…"
  },
  "factor_range": {"min": 0.8983, "max": 1.0329},
  "model_mass_kg": 75.337,
  "software": {"go2kin_core": "0.1.0.dev0", "git_commit": "…", "git_dirty": false, "python": "3.11.…", "numpy": "2.4.6", "opensim": "4.6"},
  "warnings": ["no subject mass given: the scaled model keeps the generic model's total mass, 75.337 kg"],
  "error": null
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version`, `kind` | string | `"0.1"`, `"go2kin.ik_scale_record"` |
| `spec_version` | string | Version of the scaling method (`SPEC_VERSION` in `pipeline/ik_scale_step.py`) |
| `status` | string | `"completed"` or `"failed"` |
| `started_at`, `finished_at` | string | ISO 8601 local times, with their UTC offset |
| `duration_s` | number | Seconds, ≥ 0 |
| `binding.name`, `binding.keypoint_set` | string | The binding used. `keypoint_set` is null only in a failed record whose binding was not found |
| `inputs.pose3d_filt`, `inputs.kinematic_model`, `inputs.markers`, `inputs.scaling_setup` | `{file, sha256}` | The files read: the run's `pose3d_filt.h5` and the binding's three OpenSim files. Null only in a failed record that did not reach them |
| `inputs.subject` | `{subject_id, mass_kg}` or null | The `subject.json` given, or null. `mass_kg` is null when the file has no mass |
| `outputs.model`, `outputs.setup` | `{file, sha256}` | The two files written. A failed record has no `model`, and has `setup` only if ScaleTool ran |
| `person` | int | Person row of `pose3d_filt.h5` |
| `frames.first`, `frames.last` | int | The frame range, both ends included |
| `frames.fps` | number | Frame rate of `pose3d_filt.h5` (Hz); null only in a failed record |
| `fixed` | object | The method's fixed choices, `{value, source}` each (`FIXED["ik_scale"]` in `pipeline/method_parameters.py`; `docs/parameters.md`) |
| `measurements.<name>.pairs[]` | list | One entry per keypoint pair of the measurement, in the order of the binding's scaling setup |
| `….keypoints` | `[a, b]` | The two keypoints (marker names) |
| `….frames_used` | int | Frames of the range where both keypoints have state 1 or 2 |
| `….measured_m` | number or null | Mean over those frames of the pair's 3D distance (m); null when `frames_used` is 0 |
| `….sd_m` | number or null | Sample standard deviation (n − 1) of that distance (m); null below 2 frames. The spread of a pair over the frames, and the first quality figure of a scaling: a true static gives millimetres, a moving stretch more |
| `….model_m` | number | The pair's distance on the unscaled model, in its default pose (m) |
| `….ratio` | number or null | `measured_m / model_m`; null when `frames_used` is 0 |
| `measurements.<name>.factor` | number or null | Mean of the ratios of the pairs that have a frame. Null only in a failed record (no pair had a frame) |
| `measurements.<name>.bodies` | list of strings | The bodies the factor scales, on X, Y and Z |
| `factor_range` | `{min, max}` or null | The smallest and largest factor; null only in a failed record |
| `model_mass_kg` | number or null | Total mass of the scaled model, read back from it (kg); null only in a failed record |
| `software` | object | `go2kin_core`, `git_commit`, `git_dirty`, `python`, `numpy`, `opensim` |
| `warnings` | list of strings | See below |
| `error` | string or null | `"<ExceptionType>: <message>"` in a failed record; null in a completed one |

**Warnings:**

- no subject mass given (no subject, or a subject without mass): the model keeps the generic model's total mass, with its value;
- a pair with no frame in the range: named, and left out of its measurement's factor;
- a pair with fewer frames than the range holds: named, with the two counts.

## The method, in order

1. **Check** the binding against the pose data (`check_binding_against_pose`), with the pose model's keypoint set from the run's `records/pose2d.json` (`models.pose.keypoint_set`) and the keypoint names of `pose3d_filt.h5`.
2. **Measure.** Take each pair of each measurement of the binding's scaling setup. In every frame of the range where both keypoints have state 1 or 2, compute the 3D distance between them. Then take the mean and the standard deviation of that distance over those frames. The mean is of the distances, not the distance between mean positions; ScaleTool's own measurement-based scaling averages the same way (session 9a).
3. **Model distances.** Load the binding's model, replace its markers by the binding's, and measure the same pairs between the markers' positions in ground in the default pose.
4. **Ratios and factors.** A pair's ratio is measured ÷ model. A measurement's factor is the mean of the ratios of its pairs that have at least one frame. Each measurement of the shipped binding holds its left and right pair, so left and right are pooled.
5. **Apply.** ScaleTool applies each measurement's factor to that measurement's bodies, on X, Y and Z alike, as manual scale factors. Marker placement is off: the keypoint markers scale with their bone and are not moved.
6. **Mass.** If a `subject.json` with a mass is given, ScaleTool sets the scaled model's total mass to it, keeping the generic model's distribution among the bodies (`preserve_mass_distribution`). Otherwise the mass is left as OpenSim leaves it, the generic model's 75.337 kg, unscaled, and the record warns.
7. **Check the result.** Before the folder is complete:
   - the scaled model loads;
   - it has exactly the binding's markers, each on its body;
   - every body's geometry scale factors, divided by the generic model's, equal the factor of its measurement on X, Y and Z, to 1e-6;
   - its total mass equals the subject's, to 1e-6 kg, when one was given.

There is no frame selection, no outlier rule, no per-axis factor and no use of height.

**Mass.** The mass changes neither the scale factors nor inverse kinematics, which uses only the geometry. It matters to anyone who later uses the scaled model for dynamics (inverse dynamics, muscle-driven simulation): there, a model left at the generic 75.337 kg is wrong for anyone else.

**How OpenSim is run.** Every OpenSim call happens in a child Python process whose working folder is a temporary folder: the model with the binding's markers, the setup, ScaleTool's output and OpenSim's log all live there. The caller's process does not import OpenSim and its working folder is never changed. OpenSim's console output is shown only in the error of a failed call. ScaleTool's `run()` returns `False` even when it succeeds (session 9a), so success is judged by step 7, never by that value.

## Rules

**The record** (`ik_scale_record_from_dict`, run by the reader and the writer): every field of the table is required and no other is allowed. Every type and range is as in the table. In addition:

- `measured_m` and `ratio` are null exactly when `frames_used` is 0;
- `sd_m` is null exactly when `frames_used` is below 2;
- `factor` is null exactly when no pair of its measurement has a frame;
- `factor_range` holds the smallest and largest factor;
- a completed record has both outputs, at least one measurement, every factor, `factor_range`, `model_mass_kg`, `frames.fps` and the four input files, and `error` null;
- a failed record has an `error` and no `outputs.model`.

**A failed call** writes `ik_scale.json` with status `failed` and the error, leaves no `model_scaled.osim`, and raises. If ScaleTool ran, it also leaves `ik_scale_setup.xml`, the setup that failed. Bad arguments, and output files that already exist, are refused before anything is written. Delete the folder (or choose another) to try again.

**The folder belongs to a binding** (`check_ik_scale_folder(folder, binding)`). It passes when all of these hold, checked in this order:

1. `ik_scale.json` is a valid record with status `completed`;
2. its `binding.name` is the binding's name;
3. its `inputs.kinematic_model.sha256` is the SHA-256 the binding's `binding.json` gives its model;
4. `model_scaled.osim` exists and has the SHA-256 written in the record.

Otherwise it raises a `ValueError` naming the folder, the file and the entry, e.g. `…\P01: model_scaled.osim: SHA-256: is 3f…, ik_scale.json says 9a…`.

## What the folder does not hold

- **No geometry.** No `.vtp` meshes: OpenSim warns about them and goes on.
- **No run-time changes of the `ik` stage.** The scaled model keeps the generic model's coordinate limits, locks and forces. Unclamping, locking and removing forces are the `ik` stage's, made in memory and recorded in its run record.
- **No pose data** and no marker file: the setup applies manual factors, which need none.
- **Nothing from the temporary folder** except the setup and the scaled model.

## Reading it

Python, with go2kin-core:

```python
from go2kin_core.formats.ik_scale_formats import check_ik_scale_folder, read_ik_scale_record
from go2kin_core.formats.kinematic_binding import find_kinematic_binding
from go2kin_core.pipeline.ik_scale_step import ik_scale_model

record = ik_scale_model(run, person=0, frames=(270, 290), output_dir=folder)   # absolute paths
{name: m["factor"] for name, m in record["measurements"].items()}             # {"torso": 0.9686, ...}

binding = find_kinematic_binding("halpe26_rlu2023")
record = check_ik_scale_folder(folder, binding)     # raises unless the folder is this binding's, intact
model_path = folder / record["outputs"]["model"]["file"]
```

MATLAB:

```matlab
r = jsondecode(fileread(fullfile(folder, 'ik_scale.json')));
r.status                         % 'completed'
r.measurements.thigh.factor      % 0.9194
```
