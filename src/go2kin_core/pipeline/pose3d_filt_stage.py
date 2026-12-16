"""The pose3d_filt stage: camera gate, gap fill and low-pass filter of the 3D points -> pose3d_filt.h5 +
records/pose3d_filt.json.

Reads pose3d.h5 of the run folder (points, camera_state and its camera axis), and nothing else (no
video, calibration or sync). First sets missing every solved point with fewer cameras used than
min(min_cameras_to_keep, cameras of pose3d.h5). Then, for every trajectory (one keypoint of one
person over the trial): fills the gaps of at most max_gap_s, drops the fragments shorter than
min_fragment_samples, and filters each remaining fragment alone with a Butterworth low-pass run
forward and backward (pose3d_filt_methods.gate_and_filter_trajectories). No outlier removal, no
extrapolation, no trimming of the timeline. Format: docs/formats/pose3d_filt.md.

Fingerprint (pose3d_filt_fingerprint): SHA-256 of pose3d.h5; parameter values; fixed values
(FIXED[STAGE], values only); SPEC_VERSION; no model hashes; FINGERPRINT_LIBRARIES versions.
pose3d_filt_run_fingerprint gives it without running the stage.

Entry point: pose3d_filt_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None,
calibration=None, sync=None).

Parameters (defaults) and fixed values: DEFAULTS[STAGE] and FIXED[STAGE], in pipeline/method_parameters.py.
"""

import math
import platform
from pathlib import Path

import numpy as np

import go2kin_core
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.pose3d_filt_formats import Pose3dFilt, write_pose3d_filt
from go2kin_core.formats.pose3d_formats import read_pose3d
from go2kin_core.formats.run_record import RunRecord, write_run_record
from go2kin_core.methods.pose3d_filt_methods import (
    INTERPOLATED,
    MEASURED,
    MISSING,
    gate_and_filter_trajectories,
    max_gap_frames,
    min_cameras_applied,
    raw_minus_filtered_rms,
)
from go2kin_core.pipeline import pose3d_stage
from go2kin_core.pipeline.fingerprint import fingerprint
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.run_environment import git_state, now

STAGE = "pose3d_filt"
SPEC_VERSION = "0.2"      # 0.2 (17 Dec 2026, session 7c): the camera gate before the gap fill
OUTPUT_FILE = "pose3d_filt.h5"
RECORD_FILE = "records/pose3d_filt.json"

# Libraries whose version can change the result: in the fingerprint. SciPy designs and runs the
# filter. Everything else in `software` (Python, NumPy, h5py, go2kin_core) is recorded only.
FINGERPRINT_LIBRARIES = ("scipy",)


# ---------------------------------------------------------------------------------------------
# Parameters, inputs, fingerprint
# ---------------------------------------------------------------------------------------------

def pose3d_filt_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user".

    cutoff_hz           : a finite number above 0, not a boolean (Hz); checked against the frame rate in the run
    max_gap_s           : a finite number of 0 or more, not a boolean (seconds); 0 fills nothing
    min_cameras_to_keep : an integer of at least 2, not a boolean (cameras); 2 keeps every solved point
    Unknown keys are refused.
    """
    config = {} if config is None else dict(config)
    defaults = DEFAULTS[STAGE]
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError(f"pose3d_filt config: unknown keys {unknown} (allowed: {sorted(defaults)})")
    parameters = {name: {"value": config.get(name, default), "source": "user" if name in config else "default"}
                  for name, default in defaults.items()}
    for name, lowest, unit in (("cutoff_hz", "above 0", "Hz"), ("max_gap_s", "of 0 or more", "seconds")):
        value = parameters[name]["value"]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or (value <= 0 if name == "cutoff_hz" else value < 0)):
            raise ValueError(f"pose3d_filt config: {name} must be a finite number {lowest} ({unit}), got {value!r}")
    min_cameras_to_keep = parameters["min_cameras_to_keep"]["value"]
    if (isinstance(min_cameras_to_keep, bool) or not isinstance(min_cameras_to_keep, int)
            or min_cameras_to_keep < 2):
        raise ValueError(f"pose3d_filt config: min_cameras_to_keep must be an integer of at least 2, "
                         f"got {min_cameras_to_keep!r}")
    return parameters


def _read_inputs(output_dir, files):
    """Hash and read pose3d.h5 of the run folder; fills `files` (name -> file entry). Returns the Pose3d."""
    path = output_dir / pose3d_stage.OUTPUT_FILE
    if not path.is_file():
        raise ValueError(f"pose3d_filt: {path} not found")
    files["pose3d"] = {"file": path.name, "sha256": sha256_file(path)}
    return read_pose3d(path)


def fixed_values():
    """The record's `fixed` block: FIXED[STAGE]. returns : name -> {"value", "source"}"""
    return {name: dict(entry) for name, entry in FIXED[STAGE].items()}


def library_versions():
    """Versions of FINGERPRINT_LIBRARIES (module versions)."""
    import scipy

    return {"scipy": scipy.__version__}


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


def pose3d_filt_fingerprint(input_hashes, parameters, fixed, libraries):
    """Fingerprint of a pose3d_filt run: input hashes, parameter and fixed values (not their source),
    SPEC_VERSION and FINGERPRINT_LIBRARIES versions; no model hashes.

    input_hashes : {"pose3d"} -> SHA-256
    parameters   : name -> {"value", "source"} (pose3d_filt_parameters)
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


def _fingerprint_and_inputs(output_dir, parameters, files):
    """Read the input and compute the fingerprint; used by the run and by pose3d_filt_run_fingerprint alike.

    returns : (fingerprint, Pose3d, fixed)
    """
    pose3d = _read_inputs(output_dir, files)
    fixed = fixed_values()
    hashes = {name: entry["sha256"] for name, entry in files.items()}
    return pose3d_filt_fingerprint(hashes, parameters, fixed, library_versions()), pose3d, fixed


def pose3d_filt_run_fingerprint(videos, output_dir, config, video_hashes=None, calibration=None, sync=None):
    """The fingerprint pose3d_filt_run would record for these arguments, without running the stage.

    Arguments as in pose3d_filt_run (videos, video_hashes, calibration and sync are not used).
    returns : str, "sha256:" + 64 hex characters
    """
    # videos, video_hashes, calibration and sync are not used: the stage reads pose3d.h5 only
    parameters = pose3d_filt_parameters(config)
    output_dir = _check_output_dir(output_dir)
    return _fingerprint_and_inputs(output_dir, parameters, {})[0]


# ---------------------------------------------------------------------------------------------
# The method on the stage's input, and the qa block
# ---------------------------------------------------------------------------------------------

def check_cutoff(cutoff_hz, fps, source):
    """Refuse a cut-off at or above half the frame rate (the Nyquist frequency): ValueError naming both."""
    if cutoff_hz >= fps / 2:
        raise ValueError(f"pose3d_filt: cutoff_hz {cutoff_hz} Hz is at or above half the frame rate of {source} "
                         f"(fps {fps}, fps / 2 = {fps / 2} Hz)")


def compute_pose3d_filt(pose3d, parameters, fixed):
    """The pose3d_filt method on pose3d.h5 (pose3d_filt_methods.gate_and_filter_trajectories).

    pose3d     : Pose3d; parameters : name -> {"value", "source"}; fixed : name -> {"value", "source"}
    returns    : (Pose3dFilt with float32 points, counts), counts holding what the qa block needs beyond
                 the file: n_fragments_dropped int64 (P,); masked bool (F, P, K), the solved points set
                 missing by the gate; n_cameras int, the cameras of pose3d.h5; min_applied int,
                 min(min_cameras_to_keep, n_cameras)
    """
    p = {name: entry["value"] for name, entry in parameters.items()}
    x = {name: entry["value"] for name, entry in fixed.items()}
    fps = float(pose3d.fps)
    points = pose3d.points.astype(np.float64)                                       # (F, P, K, 3), metres
    filtered, state, n_fragments_dropped, masked = gate_and_filter_trajectories(
        points, pose3d.camera_state, fps, p["max_gap_s"], p["cutoff_hz"], x["filter_order"],
        x["min_fragment_samples"], p["min_cameras_to_keep"])
    result = Pose3dFilt(keypoint_names=list(pose3d.keypoint_names), fps=fps,
                        points=filtered.astype(np.float32), state=state)
    n_cameras = len(pose3d.cameras)                                                 # the camera axis of pose3d.h5
    counts = {"n_fragments_dropped": n_fragments_dropped, "masked": masked, "n_cameras": n_cameras,
              "min_applied": min_cameras_applied(p["min_cameras_to_keep"], n_cameras)}
    return result, counts


def pose3d_filt_qa(pose3d, result, counts, max_gap):
    """The record's qa block (docs/formats/run_record.md, section pose3d_filt); JSON-ready, no NaN.

    The quality measure is computed from the two files' values as written (float32, read as float64).
    Per person, the solved points of pose3d.h5 = masked_below_min_cameras + measured +
    dropped_in_short_fragments.

    pose3d  : Pose3d, the input
    result  : Pose3dFilt, the output as written
    counts  : from compute_pose3d_filt
    max_gap : int, frames, max_gap_frames(max_gap_s, fps)
    """
    raw = pose3d.points.astype(np.float64)                                          # (F, P, K, 3)
    rms = raw_minus_filtered_rms(raw, result.points.astype(np.float64), result.state)   # (F, P), metres
    passed = np.all(np.isfinite(raw), axis=-1) & ~counts["masked"]                  # (F, P, K), solved, kept by the gate
    persons = []
    for p in range(result.n_persons):
        state = result.state[:, p]                                                  # (F, K)
        frames = np.flatnonzero(np.isfinite(rms[:, p]))                            # frames with a value
        if frames.size:
            values = rms[frames, p]
            measure = {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
                       "max": float(values.max()), "max_frame": int(frames[np.argmax(values)])}   # first if tied
        else:
            measure = None
        persons.append({
            "samples": {"masked_below_min_cameras": int(np.sum(counts["masked"][:, p])),
                        "measured": int(np.sum(state == MEASURED)),
                        "interpolated": int(np.sum(state == INTERPOLATED)),
                        "dropped_in_short_fragments": int(np.sum(passed[:, p] & (state == MISSING)))},
            "fragments_dropped": int(counts["n_fragments_dropped"][p]),
            "raw_minus_filtered_rms_m": measure,
        })
    return {
        "n_frames": int(result.n_frames),
        "fps": float(result.fps),
        "n_persons": int(result.n_persons),
        "n_keypoints": len(result.keypoint_names),
        "n_cameras": int(counts["n_cameras"]),
        "min_cameras_to_keep_applied": int(counts["min_applied"]),
        "max_gap_frames": int(max_gap),
        "persons": persons,
    }


# ---------------------------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------------------------

def _check_output_dir(output_dir):
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        raise ValueError(f"pose3d_filt: output_dir must be absolute, got {output_dir}")
    if not output_dir.is_dir():
        raise ValueError(f"pose3d_filt: output_dir {output_dir} is not a folder (it must hold pose3d.h5)")
    return output_dir


def pose3d_filt_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None, calibration=None,
                    sync=None):
    """Run the pose3d_filt stage: set missing the points of pose3d.h5 solved from too few cameras, then fill
    short gaps, drop short fragments and filter every trajectory.

    videos       : not used (the stage reads pose3d.h5); kept so that every stage has the same arguments
    output_dir   : absolute path of the run folder holding pose3d.h5; its name is the record's run_id. The
                   stage writes pose3d_filt.h5 and records/pose3d_filt.json there, and refuses if either
                   already exists
    config       : dict with any of the DEFAULTS["pose3d_filt"] parameters; None = all defaults
    device, workers, video_hashes, calibration, sync : not used (the stage runs on the CPU, in this
                   process, and reads pose3d.h5 only); kept so that every stage has the same arguments
    returns      : the RunRecord written. If the run fails after the folder checks: a "failed" record
                   is written, no pose3d_filt.h5 is left, and the error is raised. A cutoff_hz at or
                   above half the frame rate of pose3d.h5 is such a failure.
    """
    # videos, device, workers, video_hashes, calibration and sync are not used: see the docstring
    started = now()
    output_dir = _check_output_dir(output_dir)
    for name in (OUTPUT_FILE, RECORD_FILE):
        if (output_dir / name).exists():
            raise ValueError(f"pose3d_filt: {output_dir / name} already exists; not overwriting")
    parameters = pose3d_filt_parameters(config)
    (output_dir / "records").mkdir(exist_ok=True)

    run_id = output_dir.name                        # the run ID is the name of the run folder
    software = software_versions()
    files, fixed, qa, warnings, outputs = {}, {}, {}, [], {}
    fingerprint_value = None
    try:
        fingerprint_value, pose3d, fixed = _fingerprint_and_inputs(output_dir, parameters, files)
        check_cutoff(parameters["cutoff_hz"]["value"], float(pose3d.fps), output_dir / pose3d_stage.OUTPUT_FILE)
        result, counts = compute_pose3d_filt(pose3d, parameters, fixed)
        qa = pose3d_filt_qa(pose3d, result, counts, max_gap_frames(parameters["max_gap_s"]["value"], float(pose3d.fps)))
        write_pose3d_filt(output_dir / OUTPUT_FILE, result)
        outputs = {"pose3d_filt": {"file": OUTPUT_FILE, "sha256": sha256_file(output_dir / OUTPUT_FILE)}}
        record = _record(run_id, "completed", started, files, outputs, parameters, fixed, software,
                         fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
    except BaseException as exc:
        warnings.append(f"{type(exc).__name__}: {exc}")
        # A failed run leaves no output beside its record. pose3d_filt.h5 did not exist on entry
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
