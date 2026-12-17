# Run folder format

## Purpose

A run folder holds everything one processing run of one trial read and wrote: frozen copies of its input files and of the scaled models it was given, one output file per stage (and, for ik, a folder of OpenSim files), and one run record per stage. `process_trial` (`go2kin_core.pipeline.runner`) writes it.

The core knows nothing above this folder. Where run folders live, which run is current, listing and deleting runs: all of that belongs to the app.

## Conventions

- **The run ID is the folder's name.** The caller chooses the folder and so the run ID; the core enforces no format. The app names folders by local start time, `YYYY-MM-DDTHH-MM-SS` (e.g. `2026-12-09T14-05-12`), which `new_run_id()` returns. Tests and regression runs use descriptive names (`pose2d_interval4`).
- **Absolute paths** for the folder and every file passed in. Inside the folder, files are named relative to it, and run records store file names only, so a run folder can be moved or copied as a whole.
- **Stages are named by what they produce** (`pose2d`). A stage's record is `records/<stage>.json`.
- `config.json` is not copied into the folder: each stage's run record holds the parameter values it used.

## Layout

```
<output_dir>/                      the run folder; its name is the run ID
├── inputs/
│   ├── calibration.json           frozen copy of the file passed in (when one is passed)
│   ├── sync.json                  frozen copy of the file passed in (when one is passed)
│   └── models/
│       └── person<p>/             frozen copy of the model folder passed in for person row p (when models are passed):
│           ├── model_scaled.osim      its three files, byte for byte (docs/formats/ik_scale.md)
│           ├── ik_scale_setup.xml
│           └── ik_scale.json
├── pose2d.h5                      one output file per stage
├── ids.h5
├── pose3d.h5
├── pose3d_filt.h5
├── ik.h5
├── ik_opensim/                    the ik stage's OpenSim files, per person solved
│   ├── ik_opensim_person<p>.mot
│   └── ik_opensim_person<p>.osim
└── records/
    ├── pose2d.json                one run record per stage
    ├── ids.json
    ├── pose3d.json
    ├── pose3d_filt.json
    └── ik.json
```

| File | Written by | Format |
| --- | --- | --- |
| `inputs/calibration.json` | `process_trial`, when a calibration is passed | `calibration.md` |
| `inputs/sync.json` | `process_trial`, when a sync file is passed | `sync.md` |
| `pose2d.h5` | the pose2d stage (detection and 2D pose) | `pose2d.md` |
| `records/pose2d.json` | the pose2d stage, also when it fails | `run_record.md` |
| `ids.h5` | the ids stage (association and tracking); reads `pose2d.h5`, `records/pose2d.json` (the pose model's identity), `inputs/calibration.json` and `inputs/sync.json` | `ids.md` |
| `records/ids.json` | the ids stage, also when it fails | `run_record.md` |
| `pose3d.h5` | the pose3d stage (triangulation); reads `pose2d.h5`, `ids.h5` and `inputs/calibration.json` | `pose3d.md` |
| `records/pose3d.json` | the pose3d stage, also when it fails | `run_record.md` |
| `pose3d_filt.h5` | the pose3d_filt stage (gap fill and filter); reads `pose3d.h5` only | `pose3d_filt.md` |
| `records/pose3d_filt.json` | the pose3d_filt stage, also when it fails | `run_record.md` |
| `inputs/models/person<p>/` | `process_trial`, when `models` is passed | `ik_scale.md` |
| `ik.h5` | the ik stage (inverse kinematics); reads `pose3d_filt.h5`, `records/pose2d.json` (the pose model's keypoint set) and `inputs/models/person<p>/` | `ik.md` |
| `ik_opensim/` | the ik stage: the motion and the model as solved of each person solved, for the OpenSim GUI | `ik.md` |
| `records/ik.json` | the ik stage, also when it fails | `run_record.md` |

Today the pipeline has five stages, in this order: pose2d, ids, pose3d, pose3d_filt, then ik. Each later stage adds its output file and its record.

## Rules

### One calibration and one sync per run

Each input file passed to `process_trial` is copied, byte for byte, to `inputs/calibration.json` or `inputs/sync.json`, whether or not a stage that runs reads it. Stages read these frozen copies, never the files passed in.

If a frozen copy is already there, the file passed in must have the same SHA-256; a different file is refused, because a run has one calibration and one sync, and a changed file needs a new run. A file that was absent in an earlier call and is passed now is simply frozen now.

### One model per person per run

`models`, a dict person row → model folder written by `ik_scale_model`, is checked (each folder with `check_ik_scale_folder`, against the binding the ik config names) and each folder's three files are copied, byte for byte, to `inputs/models/person<p>/`, whether or not ik is in scope. The ik stage reads these frozen copies, never the folders passed in. If a person's frozen copy is already there, the folder passed in must hold the same three files; a different model is refused, because a run has one model per person, and another model needs a new run. A person given for the first time is simply frozen. The ik stage solves the persons given in this call; a frozen model not given in this call stays in `inputs/models/`, unused.

The order of the calls, since the models are scaled from the run itself:

1. `process_trial(videos, calibration, sync, run)`, without models: the first four stages run; ik is `not run`, reason `no model given`.
2. `ik_scale_model(run, person, frames, model_dir)` for each person to solve (`docs/formats/ik_scale.md`); `ik_match_models(run, model_dirs)` can say which model belongs to which person row.
3. `process_trial(videos, calibration, sync, run, models={person: model_dir})`: the first four stages are skipped and ik runs.

### What is checked before anything is written

`process_trial` checks everything the stages in scope need, and nothing else, before it writes anything:

1. `stop_after` and `force_from` name stages, and `force_from` does not come after `stop_after`.
2. The whole config is valid (`validate_config`).
3. The run folder, the videos and the input files passed in are absolute paths, and the files exist.
4. For each input file that a stage in scope reads: it was passed (`None` is an error naming the first stage that needs it); it is read with its reader, so a malformed file fails now; and every camera in `videos` is in it. A `sync.json` with status `none` or `failed` holds no offsets and is refused when a stage in scope reads it.
5. Every input file passed in matches its frozen copy, if there is one.
6. `force_from` does not name ik when `models` is `None`. When `models` is passed: each row is an integer of 0 or more, each folder passes `check_ik_scale_folder`, and each matches its frozen copy, if there is one.

An input file that no stage in scope reads is neither required nor checked. The stages in scope are those from the first to `stop_after`, or to the last stage without it. So `process_trial(videos, None, None, output_dir, stop_after="pose2d")` runs the 2D pose stage with no calibration and no sync, as a calibration made from the 2D keypoints needs: run to pose2d, calibrate outside the core, then call `process_trial` again on the same folder with the calibration; pose2d is skipped and the rest runs.

### The skip rule

For each stage in scope, in order, the stage is **skipped** when all four hold:

1. its output file exists;
2. its record exists and has status `completed`;
3. the record's fingerprint equals the fingerprint computed now from the current inputs, parameters, fixed values, method version, models and libraries;
4. the output file's SHA-256 equals the one in the record.

Otherwise it **runs**, and so does every later stage in scope, whatever their own state. Before a stage runs, its output file and record are removed (with `ik_opensim/` for ik), and so are those of every later stage, including stages after `stop_after`, so nothing downstream of a rerun looks current. The skip rule does not look at `ik_opensim/`: nothing in the core reads it.

A stage that takes models (ik) is **not run** when `models` is `None`, with the reason `no model given`; its files stay as they are, unless an earlier stage ran in this call and so removed them.

Why a stage ran is one of six fixed reasons:

| Reason | When |
| --- | --- |
| `no output file` | condition 1 failed |
| `record missing or not completed` | condition 2 failed (a record that cannot be read counts as missing) |
| `fingerprint differs` | condition 3 failed |
| `output file changed since its record` | condition 4 failed |
| `forced` | the stage is `force_from` |
| `an earlier stage ran` | an earlier stage in this call ran |

If a stage fails, it writes its record with status `failed` and no output file, later stages do not run, and the error is raised. Calling `process_trial` again with the same arguments resumes from that stage.

`process_trial` returns, in pipeline order, each stage's outcome (`skipped`, `ran`, or `not run` for stages after `stop_after` and for ik without models), the reason when it ran, and its run record when there is one. It logs one line per stage with the same information, and one line `<stage>: starting (<reason>)` when a stage starts to run (logger `go2kin_core.pipeline.runner`).

### Seeding a run from an earlier one

`seed_run(new_run, from_run)` starts a new run folder (one that does not exist or is empty) from an earlier run. For each stage in pipeline order, while the stage's record in `from_run` is `completed` and its output file's SHA-256 matches the record, it copies the output file and the record, byte for byte (and `ik_opensim/` with ik). It stops at the first stage that is missing, failed or altered.

`inputs/` is not copied: the new run freezes whatever files and models `process_trial` is then given; a seeded ik is skipped only when it is given the same models. That is the point after a recalibration: seed, then call `process_trial` on the new folder with the new calibration; the stages whose fingerprint does not cover the calibration (pose2d) are skipped, the rest (ids and pose3d, which read the calibration, and pose3d_filt after them) run. The new run does not depend on the old one, which can be deleted.

**A seeded stage is recognised by its record's `run_id`.** A copied record keeps the `run_id` of the run that computed the stage, so in a seeded run it differs from the folder's name. No other field marks it.

## Reading it

Python, with go2kin-core:

```python
from pathlib import Path
from go2kin_core.formats.run_record import read_run_record
from go2kin_core.formats.pose2d_formats import read_pose2d

run = Path(r"D:\data\P01\runs\2026-12-09T14-05-12")
record = read_run_record(run / "records" / "pose2d.json")
record.status, record.fingerprint            # "completed", "sha256:…"
seeded = record.run_id != run.name           # True if the stage was computed in another run
pose2d = read_pose2d(run / record.outputs["pose2d"]["file"])
```

MATLAB:

```matlab
r = jsondecode(fileread(fullfile(run, 'records', 'pose2d.json')));
r.status                                     % 'completed'
[~, name] = fileparts(run);
seeded = ~strcmp(r.run_id, name);
```
