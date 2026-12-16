"""The pose3d stage: one 3D point per person, common frame and keypoint -> pose3d.h5 + records/pose3d.json.

Reads pose2d.h5 and ids.h5 of the run folder, and the run's frozen calibration.json (not
sync.json: the common timeline is the one in ids.h5, camera_frame). For every person of ids.h5,
common frame and keypoint of the pose model: each camera's keypoint and score for that person's
detection; a camera is available for the point when it sees the person, the keypoint scores at
least keypoint_score and its undistortion converged; the point is solved from the available
cameras by pose3d_methods.triangulate_with_selection; its score is the mean keypoint score of the
cameras used. Format: docs/formats/pose3d.md.

Fingerprint (pose3d_fingerprint): SHA-256 of pose2d.h5, of ids.h5 and of the calibration;
parameter values; fixed values (FIXED[STAGE] and the three undistortion constants of
methods/camera.py, values only); SPEC_VERSION; no model hashes; FINGERPRINT_LIBRARIES versions.
pose3d_run_fingerprint gives it without running the stage.

Entry point: pose3d_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None,
calibration=None, sync=None).

Parameters (defaults) and fixed values: DEFAULTS[STAGE] and FIXED[STAGE], in
pipeline/method_parameters.py.
"""

import math
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import go2kin_core
from go2kin_core.formats.calibration import read_calibration, rotation_matrix
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ids_formats import read_ids
from go2kin_core.formats.pose2d_formats import read_pose2d
from go2kin_core.formats.pose3d_formats import Pose3d, write_pose3d
from go2kin_core.formats.run_record import RunRecord, write_run_record
from go2kin_core.methods.camera import normalised_projection_matrix, undistort_points
from go2kin_core.methods.pose3d_methods import AVAILABLE_NOT_USED, NOT_AVAILABLE, USED, triangulate_with_selection
from go2kin_core.pipeline import ids_stage, pose2d_stage
from go2kin_core.pipeline.fingerprint import fingerprint
from go2kin_core.pipeline.ids_stage import timeline_arrays, undistortion_fixed_values
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.run_environment import git_state, now

STAGE = "pose3d"
SPEC_VERSION = "0.1"
OUTPUT_FILE = "pose3d.h5"
RECORD_FILE = "records/pose3d.json"

# Libraries whose version can change the result: in the fingerprint. OpenCV undistorts the
# points. Everything else in `software` (Python, NumPy, h5py, go2kin_core) is recorded only;
# SciPy is not on this stage's path.
FINGERPRINT_LIBRARIES = ("opencv",)


# ---------------------------------------------------------------------------------------------
# Parameters, inputs, fingerprint
# ---------------------------------------------------------------------------------------------

def pose3d_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user".

    residual_threshold_m : a finite number above 0, not a boolean (metres)
    min_cameras_to_solve : an integer of at least 2, not a boolean (cameras)
    Unknown keys are refused.
    """
    config = {} if config is None else dict(config)
    defaults = DEFAULTS[STAGE]
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError(f"pose3d config: unknown keys {unknown} (allowed: {sorted(defaults)})")
    parameters = {name: {"value": config.get(name, default), "source": "user" if name in config else "default"}
                  for name, default in defaults.items()}
    threshold = parameters["residual_threshold_m"]["value"]
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or threshold <= 0):
        raise ValueError(f"pose3d config: residual_threshold_m must be a finite number above 0 (metres), "
                         f"got {threshold!r}")
    min_cameras_to_solve = parameters["min_cameras_to_solve"]["value"]
    if (isinstance(min_cameras_to_solve, bool) or not isinstance(min_cameras_to_solve, int)
            or min_cameras_to_solve < 2):
        raise ValueError(f"pose3d config: min_cameras_to_solve must be an integer of at least 2, "
                         f"got {min_cameras_to_solve!r}")
    return parameters


@dataclass(eq=False)
class Pose3dInputs:
    """What the stage reads, checked (_read_inputs).

    files : input name ("pose2d", "ids", "calibration") -> {"file": name, "sha256": hex}
    pose2d, ids, calibration : the files' contents (Pose2d, Ids, Calibration)
    """

    files: dict
    pose2d: object
    ids: object
    calibration: object


def _read_inputs(output_dir, calibration, files):
    """Read and check the stage's inputs; fills `files` (name -> file entry) as each file is hashed.

    Every camera of ids.h5 must be in pose2d.h5 and in the calibration, and every frame and
    detection ids.h5 names must exist in pose2d.h5. Raises ValueError naming the file and what it lacks.
    """
    if calibration is None:
        raise ValueError("pose3d: calibration is None; the pose3d stage reads calibration.json")
    if not Path(calibration).is_absolute():
        raise ValueError(f"pose3d: calibration path must be absolute, got {calibration}")
    calibration = Path(calibration)
    pose2d_path = output_dir / pose2d_stage.OUTPUT_FILE
    ids_path = output_dir / ids_stage.OUTPUT_FILE
    for path in (pose2d_path, ids_path, calibration):
        if not path.is_file():
            raise ValueError(f"pose3d: {path} not found")
    for name, path in (("pose2d", pose2d_path), ("ids", ids_path), ("calibration", calibration)):
        files[name] = {"file": path.name, "sha256": sha256_file(path)}

    pose2d = read_pose2d(pose2d_path)
    ids = read_ids(ids_path)
    cal = read_calibration(calibration)
    missing = [c for c in ids.cameras if c not in pose2d.cameras]
    if missing:
        raise ValueError(f"pose3d: cameras {missing} of {ids_path} are not in {pose2d_path}")
    missing = [c for c in ids.cameras if c not in cal.cameras]
    if missing:
        raise ValueError(f"pose3d: cameras {missing} of {ids_path} are not in {calibration}")

    # ids.h5 must index into this pose2d.h5: its frames exist and its detections are filled slots.
    for c, cam_id in enumerate(ids.cameras):
        cam = pose2d.cameras[cam_id]
        frame = ids.camera_frame[:, c]                                              # (F,)
        beyond = frame >= cam.n_frames
        if beyond.any():
            f = int(np.flatnonzero(beyond)[0])
            raise ValueError(f"pose3d: {ids_path} gives {cam_id} frame {int(frame[f])} at common frame {f}, but "
                             f"{cam_id} has {cam.n_frames} frames in {pose2d_path}")
        f, p = np.nonzero(ids.ids[:, :, c] >= 0)                                    # (n,), (n,)
        d = ids.ids[f, p, c]                                                        # (n,)
        empty = d >= cam.n_detections[frame[f]]
        if empty.any():
            i = int(np.flatnonzero(empty)[0])
            raise ValueError(f"pose3d: {ids_path} gives person {int(p[i])} detection {int(d[i])} of {cam_id} at "
                             f"common frame {int(f[i])} ({cam_id} frame {int(frame[f[i]])}), but that frame has "
                             f"{int(cam.n_detections[frame[f[i]]])} detection(s) in {pose2d_path}")
    return Pose3dInputs(files=files, pose2d=pose2d, ids=ids, calibration=cal)


def fixed_values():
    """The record's `fixed` block: FIXED[STAGE] and the undistortion constants of methods/camera.py.

    returns : name -> {"value", "source"}
    """
    fixed = {name: dict(entry) for name, entry in FIXED[STAGE].items()}
    fixed.update(undistortion_fixed_values())
    return fixed


def library_versions():
    """Versions of FINGERPRINT_LIBRARIES (module versions)."""
    import cv2

    return {"opencv": cv2.__version__}


def software_versions():
    """Versions for the run record's `software` block; FINGERPRINT_LIBRARIES entries are plain strings."""
    import h5py

    commit, dirty = git_state()
    return {
        "go2kin_core": go2kin_core.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        **library_versions(),
    }


def pose3d_fingerprint(input_hashes, parameters, fixed, libraries):
    """Fingerprint of a pose3d run: input hashes, parameter and fixed values (not their source),
    SPEC_VERSION and FINGERPRINT_LIBRARIES versions; no model hashes.

    input_hashes : {"pose2d", "ids", "calibration"} -> SHA-256
    parameters   : name -> {"value", "source"} (pose3d_parameters)
    fixed        : name -> {"value", "source"} (fixed_values)
    libraries    : dict holding at least FINGERPRINT_LIBRARIES -> version
    """
    return fingerprint(
        input_hashes=dict(input_hashes),
        parameters={name: p["value"] for name, p in parameters.items()},
        fixed={name: f["value"] for name, f in fixed.items()},
        spec_version=SPEC_VERSION,
        model_hashes={},
        library_versions={name: libraries[name] for name in FINGERPRINT_LIBRARIES},
    )


def _fingerprint_and_inputs(output_dir, parameters, calibration, files):
    """Read the inputs and compute the fingerprint; used by the run and by pose3d_run_fingerprint alike.

    returns : (fingerprint, Pose3dInputs, fixed)
    """
    inputs = _read_inputs(output_dir, calibration, files)
    fixed = fixed_values()
    hashes = {name: entry["sha256"] for name, entry in inputs.files.items()}
    return pose3d_fingerprint(hashes, parameters, fixed, library_versions()), inputs, fixed


def pose3d_run_fingerprint(videos, output_dir, config, video_hashes=None, calibration=None, sync=None):
    """The fingerprint pose3d_run would record for these arguments, without running the stage.

    Arguments as in pose3d_run (videos, video_hashes and sync are not used).
    returns : str, "sha256:" + 64 hex characters
    """
    # videos, video_hashes and sync are not used: the stage reads pose2d.h5, ids.h5 and the calibration
    parameters = pose3d_parameters(config)
    output_dir = _check_output_dir(output_dir)
    return _fingerprint_and_inputs(output_dir, parameters, calibration, {})[0]


# ---------------------------------------------------------------------------------------------
# The per-person arrays and the method, on the stage's inputs
# ---------------------------------------------------------------------------------------------

def person_arrays(timeline, ids):
    """Each person's detection in each camera, picked out of the timeline arrays by its ids.h5 index (ours).

    timeline : dict from ids_stage.timeline_arrays: keypoints float64 (F, C, D, K, 2), pixels in the
               original image; keypoint_scores float64 (F, C, D, K); NaN in empty slots and where a
               camera has no frame
    ids      : int32 (F, P, C), index of person p's detection in camera c (ids.h5); -1 = not seen
    returns  : keypoints float64 (F, P, C, K, 2), pixels in the original image;
               keypoint_scores float64 (F, P, C, K); NaN where camera c does not see person p
    """
    F, P, C = ids.shape
    seen = ids >= 0                                                                 # (F, P, C)
    d = np.where(seen, ids, 0)                                                      # (F, P, C), slot 0 if not seen
    f = np.arange(F)[:, None, None]                                                 # (F, 1, 1)
    c = np.arange(C)[None, None, :]                                                 # (1, 1, C)
    keypoints = timeline["keypoints"][f, c, d]                                      # (F, P, C, K, 2)
    keypoint_scores = timeline["keypoint_scores"][f, c, d]                          # (F, P, C, K)
    keypoints[~seen] = np.nan
    keypoint_scores[~seen] = np.nan
    return keypoints, keypoint_scores


def compute_pose3d(inputs, parameters, fixed):
    """The pose3d stage's method on checked inputs (steps 2 and 3 of the stage).

    inputs     : Pose3dInputs
    parameters : name -> {"value", "source"}; fixed : name -> {"value", "source"}
    returns    : (Pose3d, counts), counts holding what the qa block needs beyond the file:
                 seen bool (F, P), the persons seen in ids.h5; points_not_undistorted int
    """
    p = {name: entry["value"] for name, entry in parameters.items()}
    x = {name: entry["value"] for name, entry in fixed.items()}
    pose2d, ids, cal = inputs.pose2d, inputs.ids, inputs.calibration
    cameras = list(ids.cameras)
    F, P, C, K = ids.n_frames, ids.n_persons, len(cameras), len(pose2d.keypoint_names)

    # Step 2: each person's keypoints and scores per camera; normalised points; available cameras.
    timeline = timeline_arrays(pose2d, cameras, ids.camera_frame)
    pixels, scores = person_arrays(timeline, ids.ids)                               # (F, P, C, K, 2), (F, P, C, K)
    points_2d = np.full_like(pixels, np.nan)                                        # (F, P, C, K, 2) normalised
    for c, cam_id in enumerate(cameras):
        cam = cal.cameras[cam_id]
        points_2d[:, :, c] = undistort_points(pixels[:, :, c], cam.matrix, cam.distortions, cam.model)
    given = np.all(np.isfinite(pixels), axis=-1)                                    # (F, P, C, K)
    undistorted = np.all(np.isfinite(points_2d), axis=-1)                           # (F, P, C, K)
    available = (ids.ids[..., None] >= 0) & (scores >= x["keypoint_score"]) & undistorted   # (F, P, C, K)
    projections = np.stack([normalised_projection_matrix(rotation_matrix(cal.cameras[c]), cal.cameras[c].translation)
                            for c in cameras])                                      # (C, 3, 4)

    # Step 3: one call for every point, flattened to N = F * P * K (the camera axis last but one).
    def flatten(a):                                                                 # (F, P, C, K, ...) -> (N, C, ...)
        return np.moveaxis(a, 2, 3).reshape((F * P * K, C) + a.shape[4:])

    def unflatten(a):                                                               # (N, C) -> (F, P, C, K)
        return np.moveaxis(a.reshape(F, P, K, C), 3, 2)

    flat_scores = flatten(scores)                                                   # (N, C)
    points_3d, camera_state, residuals = triangulate_with_selection(
        flatten(points_2d), flat_scores, flatten(available), projections,
        p["residual_threshold_m"], p["min_cameras_to_solve"])                      # (N, 3), (N, C), (N, C)
    used = camera_state == USED                                                     # (N, C)
    n_used = used.sum(axis=1)                                                       # (N,)
    solved = n_used > 0
    score = np.full(F * P * K, np.nan)                                              # (N,)
    score[solved] = np.where(used, flat_scores, 0.0)[solved].sum(axis=1) / n_used[solved]

    result = Pose3d(cameras=cameras, keypoint_names=list(pose2d.keypoint_names), fps=float(ids.fps),
                    points=points_3d.reshape(F, P, K, 3).astype(np.float32),
                    score=score.reshape(F, P, K).astype(np.float32),
                    camera_state=unflatten(camera_state).astype(np.uint8),
                    residual=unflatten(residuals).astype(np.float32))
    counts = {"seen": np.any(ids.ids >= 0, axis=2),
              "points_not_undistorted": int(np.sum(given & ~undistorted))}
    return result, counts


def pose3d_qa(result, counts):
    """The record's qa block (docs/formats/run_record.md, section pose3d); JSON-ready, no NaN.

    result : Pose3d; counts : from compute_pose3d
    """
    state = result.camera_state                                                     # (F, P, C, K)
    solved = np.all(np.isfinite(result.points), axis=-1)                            # (F, P, K)
    n_used = np.sum(state == USED, axis=2)                                          # (F, P, K)
    n_available = np.sum(state != NOT_AVAILABLE, axis=2)                            # (F, P, K)
    seen = np.broadcast_to(counts["seen"][:, :, None], solved.shape)                # (F, P, K)
    missing = seen & ~solved
    left_out = (state == AVAILABLE_NOT_USED) & solved[:, :, None, :]                # (F, P, C, K)

    def quantiles(values):
        values = values.astype(np.float64)
        if values.size == 0:
            return {"median": None, "p95": None}
        return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}

    return {
        "n_frames": int(result.n_frames),
        "fps": float(result.fps),
        "n_persons": int(result.n_persons),
        "n_keypoints": len(result.keypoint_names),
        "points": {
            "person_seen": int(seen.sum()),
            "solved": int(solved.sum()),
            "missing_fewer_than_2_available": int(np.sum(missing & (n_available < 2))),
            "missing_no_set_passed": int(np.sum(missing & (n_available >= 2))),
        },
        "solved_by_cameras_used": {str(n): int(np.sum(solved & (n_used == n)))
                                   for n in range(2, len(result.cameras) + 1)},
        "solved_from_fewer_than_available": int(np.sum(solved & (n_used < n_available))),
        "cameras_left_out": {cam: int(left_out[:, :, c].sum()) for c, cam in enumerate(result.cameras)},
        "residual_m": quantiles(result.residual[state == USED]),
        "residual_left_out_m": quantiles(result.residual[left_out]),
        "points_not_undistorted": int(counts["points_not_undistorted"]),
    }


# ---------------------------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------------------------

def _check_output_dir(output_dir):
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        raise ValueError(f"pose3d: output_dir must be absolute, got {output_dir}")
    if not output_dir.is_dir():
        raise ValueError(f"pose3d: output_dir {output_dir} is not a folder (it must hold pose2d.h5 and ids.h5)")
    return output_dir


def pose3d_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None, calibration=None,
               sync=None):
    """Run the pose3d stage: triangulate every keypoint of every person of ids.h5, choosing the cameras.

    videos       : not used (the stage reads pose2d.h5); kept so that every stage has the same arguments
    output_dir   : absolute path of the run folder holding pose2d.h5 and ids.h5; its name is the record's
                   run_id. The stage writes pose3d.h5 and records/pose3d.json there, and refuses if either
                   already exists
    config       : dict with any of the DEFAULTS["pose3d"] parameters; None = all defaults
    device, workers, video_hashes : not used (the stage runs on the CPU, in this process); kept so that
                   every stage has the same arguments
    calibration  : absolute path of the run's frozen calibration.json
    sync         : not used (the common timeline is the one in ids.h5); kept so that every stage has the
                   same arguments
    returns      : the RunRecord written. If the run fails after the folder checks: a "failed" record
                   is written, no pose3d.h5 is left, and the error is raised.
    """
    # videos, device, workers, video_hashes and sync are not used: see the docstring
    started = now()
    output_dir = _check_output_dir(output_dir)
    for name in (OUTPUT_FILE, RECORD_FILE):
        if (output_dir / name).exists():
            raise ValueError(f"pose3d: {output_dir / name} already exists; not overwriting")
    parameters = pose3d_parameters(config)
    (output_dir / "records").mkdir(exist_ok=True)

    run_id = output_dir.name                        # the run ID is the name of the run folder
    software = software_versions()
    files, fixed, qa, warnings, outputs = {}, {}, {}, [], {}
    fingerprint_value = None
    try:
        fingerprint_value, inputs, fixed = _fingerprint_and_inputs(output_dir, parameters, calibration, files)
        result, counts = compute_pose3d(inputs, parameters, fixed)
        qa = pose3d_qa(result, counts)
        if qa["points_not_undistorted"] > 0:
            warnings.append(f"{qa['points_not_undistorted']} keypoint(s) of the persons' detections could not be "
                            "undistorted (the round trip failed) and were not used")
        write_pose3d(output_dir / OUTPUT_FILE, result)
        outputs = {"pose3d": {"file": OUTPUT_FILE, "sha256": sha256_file(output_dir / OUTPUT_FILE)}}
        record = _record(run_id, "completed", started, files, outputs, parameters, fixed, software,
                         fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
    except BaseException as exc:
        warnings.append(f"{type(exc).__name__}: {exc}")
        # A failed run leaves no output beside its record. pose3d.h5 did not exist on entry
        # (checked above, before the try), so this file can only be this run's.
        outputs = {}
        (output_dir / OUTPUT_FILE).unlink(missing_ok=True)
        record = _record(run_id, "failed", started, files, outputs, parameters, fixed, software,
                         fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
        raise
    return record


def _record(run_id, status, started, files, outputs, parameters, fixed, software, fingerprint_value, warnings, qa):
    finished = now()
    return RunRecord(
        stage=STAGE,
        spec_version=SPEC_VERSION,
        run_id=run_id,
        status=status,
        started_at=started.isoformat(timespec="seconds"),
        finished_at=finished.isoformat(timespec="seconds"),
        duration_s=(finished - started).total_seconds(),
        inputs=dict(files),
        outputs=outputs,
        parameters=parameters,
        fingerprint=fingerprint_value,
        fixed=fixed,
        models={},
        software=software,
        execution={},
        warnings=warnings,
        qa=qa,
    )
