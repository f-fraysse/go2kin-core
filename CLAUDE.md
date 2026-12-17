# go2kin-core

The processing core of Go2Kin v2. Inputs: calibrated, synchronised multi-camera videos; output: 3D keypoints and kinematics. Inverse kinematics (3d keypoints -> kinematics) uses OpenSim. 
Every stage has a documented file format, a documented layer-1 function signature (shapes, units, frames), a run record written with every run, and a test on synthetic data with known answers. Keep it small. Do not add features nobody asked for.

## Layers

| Layer | Folder | What | May import |
|---|---|---|---|
| 1 methods | `src/go2kin_core/methods/` | The maths: plain functions on arrays | NumPy, SciPy; OpenCV in methods/camera.py only (the camera model); nothing from formats or pipeline |
| 2 formats | `src/go2kin_core/formats/` | One reader and one writer per file format | methods |
| 3 pipeline | `src/go2kin_core/pipeline/` | Pipeline runner: stage wrappers, `process_trial`, config, run records, reuse | formats, methods |
| — adapters | `src/go2kin_core/adapters/` | Import from other sources (Go2Kin v1, LBMC) into core input files | formats, methods |

Layer 4 (project manager, trial.json, capture, calibration with Caliscope, UI) lives in the separate Go2Kin app repo. Nothing here reads trial.json or knows about projects or sessions.

OpenSim (`opensim`) is imported only in the layer-3 modules that need it (the scaling step and the `ik` stage), inside a function that runs in a child process. Never at module level, and never by `import go2kin_core`, the runner or another stage: the module is large and slow to import, and a user who stops at 3D keypoints should not pay for it. `tests/test_package.py` checks this.

## Contract

Inputs: videos, `calibration.json`, `sync.json`, all keyed by camera ID. (subject.json has its schema here, in layer 2. It is optional: inverse kinematics does not need it.) Outputs: one file per stage plus one JSON run record per stage, in a run folder. The entry point is `process_trial(videos, calibration, sync, output_dir, config, models=None)` with explicit paths; `calibration` and `sync` may be `None` when no stage that runs reads them. Each file schema is defined once, in layer 2. Besides `process_trial`, the scaling step `ik_scale_model(run_dir, person, frames, output_dir, subject=None, binding=...)` is a separate call; it writes a model folder (`docs/formats/ik_scale.md`), which `process_trial` takes through its `models` argument and the `ik` stage reads after `check_ik_scale_folder`.

## Style (layer 1 reads like a paper's methods section)

- Explicit, named arguments; no bundled input objects or dataclasses as layer-1 inputs.
- Every function gets a docstring written with it: what it does, its source (paper, equation, or "ours"), and the shape, dtype, units and frame of every input and output.
- One function per step of the method, named as in its source. Plain NumPy over abstraction.
- A method that ignores an input keeps it in the signature and says so in a comment.
- Vectorised code keeps shapes in comments and still maps line by line to the maths.
- Write the clearest version first. Optimise only where profiling shows a stage is too slow.
- I/O and orchestration code (layers 2, 3) may be more engineered, but stays readable.
- Every numeric default carries its reason where it is defined (P14), in `pipeline/method_parameters.py`: a one-line comment with its unit and either a citation or `ours, empirical` naming the benchmark or test that set it. "Standard" or "typical" alone is not a reason. The same value, unit and reason go in the parameters table, `docs/parameters.md` (create it with the first default); changing a default updates that row in the same commit, with the date and the reason. Not this: `window_size = 7  # no unit, no source`.

Example of the wanted layer-1 style:

    def build_dlt_rows(points_2d, weights, projections):
        """Weighted DLT system, one per 3D point (Hartley & Zisserman 2004, sec. 12.2).

        points_2d   : float (N, C, 2), undistorted pixel coordinates, per point and camera
        weights     : float (N, C), weight of each view; 0 = view not used
        projections : float64 (C, 3, 4), projection matrices P = K [R | t], world in metres
        returns     : float64 (N, 2C, 4), rows x*p3 - p1 and y*p3 - p2 for each view
        """
        x, y = points_2d[..., 0:1], points_2d[..., 1:2]                       # (N, C, 1)
        p1, p2, p3 = projections[:, 0], projections[:, 1], projections[:, 2]  # (C, 4)
        row_x = weights[..., None] * (x * p3 - p1)                            # (N, C, 4)
        row_y = weights[..., None] * (y * p3 - p2)
        return np.concatenate([row_x, row_y], axis=1)                         # (N, 2C, 4)


    def solve_homogeneous(A):
        """Least-squares solution of A X = 0 with |X| = 1 (Hartley & Zisserman 2004, sec. A5.3).

        A       : float64 (N, 2C, 4), one system per point
        returns : float64 (N, 3), points in world coordinates (metres)
        """
        _, _, Vt = np.linalg.svd(A)              # all N systems at once
        return Vt[:, -1, :3] / Vt[:, -1, 3:]     # last right singular vector, dehomogenised

(Illustrates the style only; the real triangulation stage adds a score gate and camera selection.)

## Data conventions

- Camera IDs are strings `cam01`, `cam02`, …. Serial numbers are metadata only; never key on them.
- Axis order on the common timeline: frames, persons, cameras, keypoints, coordinates (xy or xyz).
- Raw 2D data stays per camera, in original-image pixel coordinates, indexed by that camera's own frame numbers (before sync is applied).
- Missing coordinates: NaN. Missing indices (e.g. person IDs): -1.
- Files are float32. Layer-1 functions compute and return float64; layer 3 casts to float32 when it writes a file. Calibration parameters are float64.
- Units: metres, seconds, pixels, radians.
- Cameras follow OpenCV conventions: x_cam = R @ X_world + t; rotation stored as a Rodrigues vector; distortion in OpenCV order (k1, k2, p1, p2, k3).
- Sync: time in camera k's video = common time + offsets_s[k]; common time 0 = reference camera's first frame.
- One camera model per calibration, applied by one shared function; no stage reimplements or skips it.
- Trajectory: one triangulated keypoint of one person over the whole trial, gaps included. Fragment: a set of consecutive frames in which a trajectory has a value. A fragment is never called a run (a run is a pipeline run) or a track (a track is a person followed over time in ids).

A new stage joins three places: runner.STAGES, config.SECTION_VALIDATORS, and DEFAULTS / FIXED in pipeline/method_parameters.py. A stage that takes the scaled models sets `Stage.check_models`; one that writes files beside its output sets `Stage.extra_folder`, so that they are removed and seeded with it.

## Environment

- Development happens in the conda env `go2kin-core` (Python 3.11), which holds only this package's dependencies. Never Caliscope or app code.
- Your shell may not have the env activated. Run every Python, pip and pytest command through the env's interpreter by full path (Francois gives it in the session prompt) or `conda run -n go2kin-core ...`. Never a bare `python` or `pip`.
- New dependencies go in `pyproject.toml` and are installed with `pip install -e ".[dev]"`; never install anything ad hoc into the env, and ask before adding a dependency.

## Rules

- Stages are named by what they produce (`pose2d`), never by number.
- A stage's files and code are named `<stage_name>_<what>` (`pose2d_stage.py`, `pose2d_run`); no file is named after a stage alone.
- Test files are named `test_<module>.py`, after the module they test.
- Absolute paths everywhere; never `os.chdir`; never find files by filename conventions (the v1 adapter is the one exception, documented there).
- Never modify input files. Raw videos are never cropped or re-encoded.
- No PyTorch. Inference (later) goes through ONNX Runtime.
- Do not change a file schema without asking Francois. Schemas carry `schema_version`.
- Tests mirror `src/`. Synthetic tests run everywhere; tests on real data are marked `regression` and skip unless `GO2KIN_REGRESSION_DIR` is set.
- Small commits with clear messages. Run the tests before each commit.
- When the spec is ambiguous or real data contradicts it, stop and ask.
- Every OpenSim job runs in a child process whose working folder is a temporary folder, and calls `opensim.Logger.removeFileSink()` before anything else: OpenSim changes the working folder while it loads a model and writes `opensim.log` beside it. An input folder (the packaged binding, a model folder, regression data) is never a working folder.
