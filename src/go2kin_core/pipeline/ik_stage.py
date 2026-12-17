"""The ik stage: inverse kinematics of every person that has a scaled model -> ik.h5 + records/ik.json, and per
person solved the OpenSim GUI pair ik_opensim/ik_opensim_person<p>.mot and .osim.

Reads pose3d_filt.h5 and records/pose2d.json (the pose model's keypoint set) of the run folder, and one model
folder per person (written by ik_scale_model; the runner gives the frozen copies in inputs/models/). The
method (session 9f prompt; docs/formats/ik.md), for each person that has a model:

1. Checks: the binding (parameter kinematic_binding) against the pose data (check_binding_against_pose);
   the model folder against the binding (check_ik_scale_folder).
2. The model as solved: the scaled model, in memory, with its forces removed, the six pelvis and six
   shoulder coordinates unclamped and pro_sup_r/l locked at 1.5708 rad. Nothing else changes.
3. Frames: a frame is solved when all IK keypoints have state 1 or 2; the solved frames are cut into runs
   of frames (ik_methods.solved_frames, runs_of_frames).
4. Axes: the points are turned from the calibration world (Z up) into OpenSim's ground (Y up).
5. Solve, with OpenSim's InverseKinematicsSolver: one marker task per IK keypoint at its weight (a weight of
   0 leaves the keypoint out), one coordinate task lumbar_extension -> 0 at lumbar_extension_weight;
   accuracy 1e-5; constraints enforced. The first frame of each run of frames is assembled from the
   model's default pose; every later frame is tracked from the frame before.
6. Read, after each frame: every coordinate, every body's pose in ground, each IK keypoint's marker;
   poses and positions turned back into the calibration world. Coordinates stay as OpenSim defines them,
   never wrapped.
A person with no model is left empty. No re-solving, re-seeding or other limits.

OpenSim runs in one child process per person (_opensim_child, through pipeline/opensim_child), whose working
folder is a temporary folder; this module never imports opensim.

Fingerprint (ik_fingerprint): SHA-256 of pose3d_filt.h5; per person row, the SHA-256 of its model_scaled.osim
and ik_scale.json; the SHA-256 of the binding's five files; parameter values; fixed values; SPEC_VERSION;
the version of opensim. ik_run_fingerprint gives it without running the stage.

Entry points: ik_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None, calibration=None,
sync=None, models=None); ik_match_models(run_dir, model_dirs), the matching helper (not called by
process_trial).

Parameters (defaults) and fixed values: DEFAULTS[STAGE] and FIXED[STAGE], in pipeline/method_parameters.py.
"""

import copy
import json
import math
import platform
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import go2kin_core
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ik_formats import Ik, write_ik, write_ik_mot
from go2kin_core.formats.ik_scale_formats import MODEL_FILE as SCALED_MODEL_FILE
from go2kin_core.formats.ik_scale_formats import RECORD_FILE as SCALE_RECORD_FILE
from go2kin_core.formats.ik_scale_formats import check_ik_scale_folder, read_ik_scale_record
from go2kin_core.formats.kinematic_binding import BINDING_FILE, check_binding_against_pose, find_kinematic_binding
from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt
from go2kin_core.formats.run_record import RunRecord, read_run_record, write_run_record
from go2kin_core.methods.ik_methods import (
    keypoint_errors,
    model_match_cost,
    near_limit,
    pair_distance_medians,
    runs_of_frames,
    segment_pose_to_world,
    solved_frames,
)
from go2kin_core.methods.ik_scale_methods import opensim_to_world, pair_distances, world_to_opensim
from go2kin_core.methods.pose3d_filt_methods import MISSING
from go2kin_core.pipeline import pose2d_stage, pose3d_filt_stage
from go2kin_core.pipeline.fingerprint import fingerprint
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.opensim_child import run_opensim_child
from go2kin_core.pipeline.run_environment import distribution_version, git_state, now

STAGE = "ik"
SPEC_VERSION = "0.1"
OUTPUT_FILE = "ik.h5"
RECORD_FILE = "records/ik.json"
EXTRA_FOLDER = "ik_opensim"           # the OpenSim GUI pairs; removed with ik.h5 whenever the stage reruns

# Libraries whose version can change the result: in the fingerprint. Read from the installed distribution,
# so that computing a fingerprint never imports OpenSim.
FINGERPRINT_LIBRARIES = ("opensim",)

# Seconds: one person's child is stopped, and the run fails, after CHILD_TIMEOUT_BASE_S + CHILD_TIMEOUT_PER_FRAME_S
# x the frames it solves. Ours (Francois, 17 Dec 2026): session 9a measured 35.7 ms per tracked frame (p95
# 58.6 ms) and about 0.2 s to load and assemble; 0.5 s per frame is about 9 times that p95, and 60 s covers
# starting Python and OpenSim.
CHILD_TIMEOUT_BASE_S = 60.0
CHILD_TIMEOUT_PER_FRAME_S = 0.5
CHILD_TIMEOUT_RULE = ("60 s + 0.5 s per frame to solve, per person; one child process per person with a model, "
                      "one after another")

WORLD_UP_AXIS = "z"                    # the calibration world's up axis, assumed by world_to_opensim
LUMBAR_COORDINATE = "lumbar_extension"
SOLVED_MODEL_FILE = "model_as_solved.osim"   # in the child's temporary folder
_MOTION_KINDS = {1: "rotation", 2: "translation", 3: "coupled"}   # OpenSim Coordinate::MotionType


def opensim_file_names(person):
    """The two OpenSim GUI files of a person, in EXTRA_FOLDER: (motion .mot, model as solved .osim)."""
    return f"ik_opensim_person{person}.mot", f"ik_opensim_person{person}.osim"


# ---------------------------------------------------------------------------------------------
# Parameters, inputs, fingerprint
# ---------------------------------------------------------------------------------------------

def _non_negative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"ik config: {name} must be a finite number of 0 or more, got {value!r}")


def keypoint_weights_applied(binding, parameters):
    """Weight of each IK keypoint: keypoint_weight, or its entry in keypoint_weights.

    binding : KinematicBinding; parameters : name -> {"value", "source"} (ik_parameters)
    returns : dict IK keypoint name -> weight (float), in the binding's order
    """
    overrides = parameters["keypoint_weights"]["value"]
    return {name: float(overrides.get(name, parameters["keypoint_weight"]["value"])) for name in binding.ik_keypoints}


def ik_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user".

    kinematic_binding       : the name of a packaged kinematic binding
    keypoint_weight         : a finite number of 0 or more, not a boolean (unitless)
    keypoint_weights        : an object IK keypoint name -> finite number of 0 or more; its keys must be IK keypoints
                              of the binding
    lumbar_extension_weight : a finite number of 0 or more, not a boolean (unitless)
    At least one IK keypoint must weigh more than 0 (OpenSim tracks every marker when given no weight).
    Unknown keys are refused.
    """
    config = {} if config is None else dict(config)
    defaults = DEFAULTS[STAGE]
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError(f"ik config: unknown keys {unknown} (allowed: {sorted(defaults)})")
    parameters = {name: {"value": copy.deepcopy(config.get(name, default)),
                         "source": "user" if name in config else "default"}
                  for name, default in defaults.items()}
    name = parameters["kinematic_binding"]["value"]
    if not isinstance(name, str) or not name:
        raise ValueError(f"ik config: kinematic_binding must be the name of a kinematic binding, got {name!r}")
    try:
        binding = find_kinematic_binding(name)
    except ValueError as e:
        raise ValueError(f"ik config: kinematic_binding: {e}") from None
    _non_negative(parameters["keypoint_weight"]["value"], "keypoint_weight")
    _non_negative(parameters["lumbar_extension_weight"]["value"], "lumbar_extension_weight")
    weights = parameters["keypoint_weights"]["value"]
    if not isinstance(weights, dict):
        raise ValueError(f"ik config: keypoint_weights must be an object keypoint name -> weight, got {weights!r}")
    for keypoint, weight in weights.items():
        if keypoint not in binding.ik_keypoints:
            raise ValueError(f"ik config: keypoint_weights: {keypoint!r} is not an IK keypoint of binding {name!r} "
                             f"(IK keypoints: {binding.ik_keypoints})")
        _non_negative(weight, f"keypoint_weights.{keypoint}")
    if not any(w > 0 for w in keypoint_weights_applied(binding, parameters).values()):
        raise ValueError("ik config: every IK keypoint has weight 0; at least one must weigh more than 0")
    return parameters


def fixed_values():
    """The record's `fixed` block: FIXED[STAGE]. returns : name -> {"value", "source"}"""
    return {name: copy.deepcopy(entry) for name, entry in FIXED[STAGE].items()}


def library_versions():
    """Versions of FINGERPRINT_LIBRARIES, from their installed distributions (opensim is not imported here)."""
    return {"opensim": distribution_version("opensim")}


def software_versions():
    """Versions for the run record's `software` block; FINGERPRINT_LIBRARIES entries are plain strings."""
    import h5py

    commit, dirty = git_state()
    return {"go2kin_core": go2kin_core.__version__, "git_commit": commit, "git_dirty": dirty,
            "python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__,
            **library_versions()}


def _check_models_argument(models, who):
    """models: a non-empty dict int row >= 0 -> absolute path of an existing folder; returns {row: Path}."""
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{who}: models must be a non-empty dict person row -> model folder, got {models!r}")
    checked = {}
    for person, folder in models.items():
        if isinstance(person, bool) or not isinstance(person, int) or person < 0:
            raise ValueError(f"{who}: models: person row must be an integer >= 0, got {person!r}")
        folder = Path(folder)
        if not folder.is_absolute() or not folder.is_dir():
            raise ValueError(f"{who}: models: person {person}: {folder} is not an absolute path to an existing folder")
        checked[person] = folder
    return dict(sorted(checked.items()))


def ik_check_models(models, config):
    """The runner's up-front check of process_trial's `models`, before anything is written.

    models  : dict person row (int) -> absolute path of a model folder written by ik_scale_model
    config  : the ik config section (the user's overrides; {} for none): names the binding
    returns : dict person row -> Path, sorted by row
    Raises ValueError for a bad row or path, or a folder that fails check_ik_scale_folder for the binding.
    """
    checked = _check_models_argument(models, "process_trial")
    binding = find_kinematic_binding(ik_parameters(config)["kinematic_binding"]["value"])
    for person, folder in checked.items():
        try:
            check_ik_scale_folder(folder, binding)
        except ValueError as e:
            raise ValueError(f"process_trial: models: person {person}: {e}") from None
    return checked


def _file_entry(path):
    return {"file": Path(path).name, "sha256": sha256_file(path)}


def _read_inputs(output_dir, models, parameters, files):
    """Hash and read what the stage reads; fills `files` (the record's inputs). Returns (Pose3dFilt, binding)."""
    path = output_dir / pose3d_filt_stage.OUTPUT_FILE
    if not path.is_file():
        raise ValueError(f"ik: {path} not found")
    files["pose3d_filt"] = _file_entry(path)
    binding = find_kinematic_binding(parameters["kinematic_binding"]["value"])
    files["kinematic_binding"] = {
        "binding": _file_entry(binding.folder / BINDING_FILE), "kinematic_model": _file_entry(binding.model_file),
        "markers": _file_entry(binding.markers_file), "scaling_setup": _file_entry(binding.scaling_setup_file),
        "ik_setup": _file_entry(binding.ik_setup_file)}
    for person, folder in models.items():
        files[f"model_person{person}"] = {"model": _file_entry(folder / SCALED_MODEL_FILE),
                                          "record": _file_entry(folder / SCALE_RECORD_FILE)}
    return read_pose3d_filt(path), binding


def _hashes(files):
    """Split the record's inputs into the fingerprint's input hashes and model hashes."""
    input_hashes = {"pose3d_filt": files["pose3d_filt"]["sha256"]}
    model_hashes = {"kinematic_binding": {name: e["sha256"] for name, e in files["kinematic_binding"].items()}}
    for key, entry in files.items():
        if key.startswith("model_person"):
            model_hashes[key[len("model_"):]] = {"model_scaled": entry["model"]["sha256"],
                                                 "ik_scale_record": entry["record"]["sha256"]}
    return input_hashes, model_hashes


def ik_fingerprint(input_hashes, model_hashes, parameters, fixed, libraries):
    """Fingerprint of an ik run: input and model hashes, parameter and fixed values (not their source),
    SPEC_VERSION and FINGERPRINT_LIBRARIES versions.

    input_hashes : {"pose3d_filt"} -> SHA-256
    model_hashes : {"kinematic_binding": {file key -> SHA-256}, "person<p>": {"model_scaled", "ik_scale_record"}}
    parameters   : name -> {"value", "source"} (ik_parameters)
    fixed        : name -> {"value", "source"} (fixed_values)
    libraries    : dict holding at least FINGERPRINT_LIBRARIES -> version
    """
    return fingerprint(
        input_hashes=dict(input_hashes),
        parameters={name: p["value"] for name, p in parameters.items()},
        fixed={name: f["value"] for name, f in fixed.items()},
        spec_version=SPEC_VERSION,
        model_hashes=dict(model_hashes),
        library_versions={name: libraries[name] for name in FINGERPRINT_LIBRARIES},
    )


def _fingerprint_and_inputs(output_dir, models, parameters, files):
    """Read the inputs and compute the fingerprint; used by the run and by ik_run_fingerprint alike.

    returns : (fingerprint, Pose3dFilt, binding, fixed)
    """
    pose, binding = _read_inputs(output_dir, models, parameters, files)
    fixed = fixed_values()
    input_hashes, model_hashes = _hashes(files)
    return ik_fingerprint(input_hashes, model_hashes, parameters, fixed, library_versions()), pose, binding, fixed


def _check_output_dir(output_dir):
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        raise ValueError(f"ik: output_dir must be absolute, got {output_dir}")
    if not output_dir.is_dir():
        raise ValueError(f"ik: output_dir {output_dir} is not a folder (it must hold pose3d_filt.h5)")
    return output_dir


def ik_run_fingerprint(videos, output_dir, config, video_hashes=None, calibration=None, sync=None, models=None):
    """The fingerprint ik_run would record for these arguments, without running the stage.

    Arguments as in ik_run (videos, video_hashes, calibration and sync are not used).
    returns : str, "sha256:" + 64 hex characters
    """
    # videos, video_hashes, calibration and sync are not used: the stage reads pose3d_filt.h5 and the models
    parameters = ik_parameters(config)
    output_dir = _check_output_dir(output_dir)
    models = _check_models_argument(models, "ik")
    return _fingerprint_and_inputs(output_dir, models, parameters, {})[0]


# ---------------------------------------------------------------------------------------------
# OpenSim, in a child process
# ---------------------------------------------------------------------------------------------

def _opensim_child(command, job_file):
    """Solve one person in this (child) process: the only function of the module that imports opensim.

    command  : "solve"
    job_file : JSON file of the job (see _solve_person); arrays are .npy files in the job's folder
    Writes coordinates.npy (T, C), rotations.npy (T, B, 3, 3), origins.npy (T, B, 3), markers.npy (T, M, 3)
    (ground, metres, radians) and the model as solved; the report (job["result"]) gives the names, kinds,
    ranges and flags of the coordinates, the body names and the solve time.
    """
    import opensim as osim

    osim.Logger.removeFileSink()      # run_opensim_child's bootstrap does it first; again here costs nothing
    if command != "solve":
        raise ValueError(f"unknown command {command!r}")
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    folder = Path(job_file).parent

    # Method step 2: the model as solved.
    model = osim.Model(job["model"])
    if job["forces_removed"]:
        model.updForceSet().clearAndDestroy()
    coordinate_set = model.updCoordinateSet()
    for name in job["unclamped"]:
        coordinate_set.get(name).set_clamped(False)
    for name, value in job["locked"].items():
        coordinate = coordinate_set.get(name)
        coordinate.setDefaultValue(float(value))
        coordinate.setDefaultLocked(True)
    model.printToXML(str(folder / job["model_as_solved"]))
    model.initSystem()

    coordinate_set = model.getCoordinateSet()
    coordinates = [coordinate_set.get(i).getName() for i in range(coordinate_set.getSize())]
    body_set = model.getBodySet()
    bodies = [body_set.get(i).getName() for i in range(body_set.getSize())]
    marker_set = model.getMarkerSet()
    read_markers = list(job["read_markers"])

    # Method step 5: the solve, one run of frames at a time.
    fps = float(job["fps"])
    frames = np.load(folder / "frames.npy")                                    # (T,), common frames
    points = np.load(folder / "points.npy")                                    # (T, M_table, 3), metres, ground
    table_markers = list(job["table_markers"])
    T = len(frames)
    q = np.zeros((T, len(coordinates)))
    rotations = np.zeros((T, len(bodies), 3, 3))
    origins = np.zeros((T, len(bodies), 3))
    markers = np.zeros((T, len(read_markers), 3))
    seconds = 0.0
    for first, last in job["runs"]:
        rows = np.flatnonzero((frames >= first) & (frames <= last))           # this run's rows
        table = osim.TimeSeriesTableVec3()
        table.setColumnLabels(table_markers)
        for i in rows:
            row = osim.RowVectorVec3(len(table_markers))
            for m in range(len(table_markers)):
                p = points[i, m]
                row[m] = osim.Vec3(float(p[0]), float(p[1]), float(p[2]))
            table.appendRow(float(frames[i] / fps), row)
        table.addTableMetaDataString("Units", "m")
        table.addTableMetaDataString("DataRate", f"{fps:g}")
        weights = osim.SetMarkerWeights()
        for name in table_markers:
            weights.cloneAndAppend(osim.MarkerWeight(name, float(job["weights"][name])))
        marker_reference = osim.MarkersReference(table, weights)
        coordinate_references = osim.SimTKArrayCoordinateReference()
        lumbar = osim.CoordinateReference(job["lumbar"]["coordinate"], osim.Constant(float(job["lumbar"]["target"])))
        lumbar.setWeight(float(job["lumbar"]["weight"]))
        coordinate_references.push_back(lumbar)
        solver = osim.InverseKinematicsSolver(model, marker_reference, coordinate_references,
                                              float(job["constraint_weight"]))
        solver.setAccuracy(float(job["accuracy"]))
        state = model.initSystem()                                             # the model's default pose
        for n, i in enumerate(rows):
            started = time.perf_counter()
            state.setTime(float(frames[i]) / fps)
            if n == 0:
                solver.assemble(state)
            else:
                solver.track(state)
            # Method step 6: read.
            model.realizePosition(state)
            q[i] = [coordinate_set.get(c).getValue(state) for c in coordinates]
            for b, body in enumerate(bodies):
                transform = body_set.get(body).getTransformInGround(state)
                R = transform.R().asMat33()
                rotations[i, b] = [[R.get(r, c) for c in range(3)] for r in range(3)]
                p = transform.p()
                origins[i, b] = [p.get(0), p.get(1), p.get(2)]
            for m, name in enumerate(read_markers):
                p = marker_set.get(name).getLocationInGround(state)
                markers[i, m] = [p.get(0), p.get(1), p.get(2)]
            seconds += time.perf_counter() - started

    for name, array in (("coordinates", q), ("rotations", rotations), ("origins", origins), ("markers", markers)):
        np.save(folder / f"{name}.npy", array)
    report = {
        "coordinates": coordinates,
        "coordinate_kinds": [_MOTION_KINDS.get(int(coordinate_set.get(c).getMotionType()), "unknown")
                             for c in coordinates],
        "ranges": [[coordinate_set.get(c).getRangeMin(), coordinate_set.get(c).getRangeMax()] for c in coordinates],
        "clamped": [bool(coordinate_set.get(c).get_clamped()) for c in coordinates],
        "locked": [bool(coordinate_set.get(c).get_locked()) for c in coordinates],
        "bodies": bodies,
        "solve_time_s": seconds,
    }
    Path(job["result"]).write_text(json.dumps(report), encoding="utf-8")


def child_timeout_s(n_frames):
    """Time limit of one person's child, seconds (CHILD_TIMEOUT_BASE_S + CHILD_TIMEOUT_PER_FRAME_S x frames)."""
    return CHILD_TIMEOUT_BASE_S + CHILD_TIMEOUT_PER_FRAME_S * n_frames


def _solve_person(model_folder, frames, runs, fps, table_markers, table_points, read_markers, weights, parameters,
                  fixed, folder):
    """Run the child for one person in `folder` (a temporary folder); returns (report, arrays).

    frames       : int (T,), the solved frames; runs : int (R, 2), its runs of frames
    table_points : float64 (T, M_table, 3), metres, OpenSim ground, the table's markers on the solved frames
    returns      : the child's report, and arrays coordinates (T, C), rotations (T, B, 3, 3), origins (T, B, 3),
                   markers (T, len(read_markers), 3) in ground
    """
    folder = Path(folder)
    np.save(folder / "frames.npy", np.asarray(frames, dtype=np.int64))
    np.save(folder / "points.npy", np.asarray(table_points, dtype=np.float64))
    x = {name: entry["value"] for name, entry in fixed.items()}
    job = {
        "model": str(Path(model_folder) / SCALED_MODEL_FILE),
        "model_as_solved": SOLVED_MODEL_FILE,
        "forces_removed": bool(x["forces_removed"]),
        "unclamped": list(x["unclamped_coordinates"]),
        "locked": dict(x["locked_coordinates"]),
        "fps": float(fps),
        "runs": np.asarray(runs).tolist(),
        "table_markers": list(table_markers),
        "weights": {name: float(weights[name]) for name in table_markers},
        "read_markers": list(read_markers),
        "lumbar": {"coordinate": LUMBAR_COORDINATE, "target": float(x["lumbar_extension_target"]),
                   "weight": float(parameters["lumbar_extension_weight"]["value"])},
        "accuracy": float(x["accuracy"]),
        "constraint_weight": "inf" if x["constraint_weight"] == "infinity" else float(x["constraint_weight"]),
    }
    report = run_opensim_child(f"{__name__}:_opensim_child", "solve", folder, job, child_timeout_s(len(frames)), STAGE)
    arrays = {name: np.load(folder / f"{name}.npy") for name in ("coordinates", "rotations", "origins", "markers")}
    return report, arrays


def _check_solution(report, arrays, n_frames, n_markers, person):
    """What came back: shapes, and finite values on every solved frame."""
    C, B = len(report["coordinates"]), len(report["bodies"])
    expected = {"coordinates": (n_frames, C), "rotations": (n_frames, B, 3, 3), "origins": (n_frames, B, 3),
                "markers": (n_frames, n_markers, 3)}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise RuntimeError(f"ik: person {person}: the solver returned {name} of shape {arrays[name].shape}, "
                               f"expected {shape}")
        if not np.all(np.isfinite(arrays[name])):
            raise RuntimeError(f"ik: person {person}: the solver returned non-finite {name}")
    unknown = [c for c, kind in zip(report["coordinates"], report["coordinate_kinds"]) if kind == "unknown"]
    if unknown:
        raise RuntimeError(f"ik: person {person}: coordinates {unknown} have an unknown motion type")


# ---------------------------------------------------------------------------------------------
# The method on the stage's input, and the qa block
# ---------------------------------------------------------------------------------------------

def _keypoint_set(output_dir):
    path = output_dir / pose2d_stage.RECORD_FILE
    if not path.is_file():
        raise ValueError(f"ik: {path} not found (the pose model's keypoint set is read from it)")
    keypoint_set = read_run_record(path).models.get("pose", {}).get("keypoint_set")
    if not isinstance(keypoint_set, str):
        raise ValueError(f"ik: {path} has no models.pose.keypoint_set (the pose model's keypoint set)")
    return keypoint_set


def _person_pair_medians(pose, person, pairs):
    """Median distance of each pair (a, b) of keypoint names over the person's frames with both (metres)."""
    names = list(pose.keypoint_names)
    index = np.array([[names.index(a), names.index(b)] for a, b in pairs], dtype=np.int64).reshape(-1, 2)
    return pair_distance_medians(pair_distances(pose.points[:, person], pose.state[:, person], index))


def _record_pairs(record):
    """The pairs of an ik_scale.json and their measured_m: ([(a, b)], float64 (M,), NaN where null)."""
    pairs = [pair for m in record["measurements"].values() for pair in m["pairs"]]
    return ([tuple(pair["keypoints"]) for pair in pairs],
            np.array([np.nan if pair["measured_m"] is None else pair["measured_m"] for pair in pairs], np.float64))


def _number_or_none(value):
    return float(value) if np.isfinite(value) else None


def compute_ik(pose, binding, models, parameters, fixed, workdir):
    """The ik method on pose3d_filt.h5 for the persons that have a model.

    pose     : Pose3dFilt; binding : KinematicBinding
    models   : dict person row -> model folder (checked with check_ik_scale_folder)
    workdir  : a temporary folder; each person's child runs in its own subfolder, which keeps its model as solved
    returns  : (Ik with float32 arrays, solutions), solutions: person row -> {"frames", "runs", "report",
               "coordinates" float64 (T, C), "solved_model" path of the model as solved}
    """
    names = list(pose.keypoint_names)
    ik_index = np.array([k for k, name in enumerate(names) if name in binding.ik_keypoints])   # file order
    ik_names = [names[k] for k in ik_index]
    weights = keypoint_weights_applied(binding, parameters)
    table = [k for k in ik_index if weights[names[k]] > 0]                     # keypoints that enter the solve
    F, P, K = pose.n_frames, pose.n_persons, len(names)
    fps = float(pose.fps)

    solutions, layout = {}, None
    for person, folder in models.items():
        state = pose.state[:, person]                                          # (F, K)
        solved = solved_frames(state, ik_index)                                # (F,)
        frames = np.flatnonzero(solved)
        runs = runs_of_frames(solved)
        points = world_to_opensim(pose.points[frames, person].astype(np.float64))   # (T, K, 3), ground
        child_folder = Path(workdir) / f"person{person}"
        child_folder.mkdir()
        report, arrays = _solve_person(folder, frames, runs, fps, [names[k] for k in table], points[:, table],
                                       ik_names, weights, parameters, fixed, child_folder)
        _check_solution(report, arrays, len(frames), len(ik_names), person)
        this_layout = (report["coordinates"], report["coordinate_kinds"], report["bodies"])
        if layout is None:
            layout = this_layout
        elif this_layout != layout:
            raise RuntimeError(f"ik: person {person}: the model's coordinates or bodies differ from the other persons'")
        solutions[person] = {"frames": frames, "runs": runs, "report": report, "coordinates": arrays["coordinates"],
                             "poses": segment_pose_to_world(arrays["rotations"], arrays["origins"]),
                             "markers": opensim_to_world(arrays["markers"]),
                             "solved_model": child_folder / SOLVED_MODEL_FILE}

    coordinate_names, coordinate_kinds, body_names = layout
    C, B = len(coordinate_names), len(body_names)
    solved = np.zeros((F, P), np.uint8)
    coordinates = np.full((F, P, C), np.nan, np.float32)
    poses = np.full((F, P, B, 4, 4), np.nan, np.float32)
    model_keypoints = np.full((F, P, K, 3), np.nan, np.float32)
    keypoint_used = np.zeros((F, P, K), np.uint8)
    for person, s in solutions.items():
        frames = s["frames"]
        solved[frames, person] = 1
        coordinates[frames, person] = s["coordinates"]
        poses[frames, person] = s["poses"]
        model_keypoints[np.ix_(frames, [person], ik_index)] = s["markers"][:, None]
        keypoint_used[np.ix_(frames, [person], table)] = 1
    result = Ik(kinematic_binding=binding.name, keypoint_names=names, coordinate_names=list(coordinate_names),
                coordinate_kinds=list(coordinate_kinds), body_names=list(body_names), fps=fps, solved=solved,
                coordinates=coordinates, segment_poses=poses, model_keypoints=model_keypoints,
                keypoint_used=keypoint_used)
    return result, solutions


def _model_folder_label(folder, output_dir):
    """The model folder as the record names it: relative to the run folder when inside it, else absolute."""
    try:
        return Path(folder).relative_to(output_dir).as_posix()
    except ValueError:
        return str(folder)


def ik_qa(pose, result, binding, models, records, solutions, fixed, output_dir):
    """The record's qa block (docs/formats/run_record.md, section ik); JSON-ready, no NaN.

    Errors are computed from the two files' values as written (float32, read as float64).
    """
    names = list(pose.keypoint_names)
    ik_index = np.array([k for k, name in enumerate(names) if name in binding.ik_keypoints])
    margin = math.radians(fixed["limit_margin"]["value"])
    persons = []
    for person in range(pose.n_persons):
        state = pose.state[:, person]
        entry = {"person": person}
        frames_with_person = int(np.sum(np.any(state[:, ik_index] != MISSING, axis=1)))
        if person not in models:
            entry.update(model=None, frames_with_person=frames_with_person, frames_solved=0)
            persons.append(entry)
            continue
        record, solution = records[person], solutions[person]
        pairs, measured = _record_pairs(record)
        subject = record["inputs"]["subject"]
        entry["model"] = {"folder": _model_folder_label(models[person], output_dir),
                          "subject_id": None if subject is None else subject["subject_id"],
                          "model_fit_m": _number_or_none(model_match_cost(_person_pair_medians(pose, person, pairs),
                                                                          measured))}
        frames = solution["frames"]
        entry["frames_with_person"] = frames_with_person
        entry["frames_solved"] = int(frames.size)
        entry["runs_of_frames"] = solution["runs"].tolist()
        measured_points = pose.points[frames, person][:, ik_index].astype(np.float64)        # (T, K_ik, 3)
        model_points = result.model_keypoints[frames, person][:, ik_index].astype(np.float64)
        fit, distance = keypoint_errors(measured_points, model_points)                         # (T,), (T, K_ik)
        if frames.size:
            i = int(np.argmax(fit))                                                            # first if tied
            entry["fit_error_m"] = {"median": float(np.median(fit)), "p95": float(np.percentile(fit, 95)),
                                    "max": float(fit[i]), "max_frame": int(frames[i])}
        else:
            entry["fit_error_m"] = None
        entry["keypoint_error_median_m"] = {names[k]: (float(np.median(distance[:, j])) if frames.size else None)
                                            for j, k in enumerate(ik_index)}
        report = solution["report"]
        limited = [c for c, name in enumerate(report["coordinates"]) if report["clamped"][c] and not report["locked"][c]]
        for c in limited:
            if report["coordinate_kinds"][c] == "translation":
                raise ValueError(f"ik: coordinate {report['coordinates'][c]!r} is clamped and translational: "
                                 "limit_margin is in degrees")
        values = result.coordinates[frames, person][:, limited].astype(np.float64)              # (T, C_limited)
        ranges = np.array(report["ranges"], dtype=np.float64).reshape(-1, 2)[limited]
        near = near_limit(values, ranges[:, 0], ranges[:, 1], margin)                          # (T, C_limited)
        entry["frames_at_a_limit"] = {report["coordinates"][c]: int(near[:, j].sum()) for j, c in enumerate(limited)}
        entry["solve_time_s"] = float(report["solve_time_s"])
        persons.append(entry)
    return {
        "n_frames": int(result.n_frames),
        "fps": float(result.fps),
        "n_persons": int(result.n_persons),
        "n_keypoints": len(result.keypoint_names),
        "n_ik_keypoints": int(len(ik_index)),
        "n_coordinates": len(result.coordinate_names),
        "n_bodies": len(result.body_names),
        "world_up_axis": WORLD_UP_AXIS,
        "persons": persons,
    }


# ---------------------------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------------------------

def _remove_outputs(output_dir):
    (output_dir / OUTPUT_FILE).unlink(missing_ok=True)
    shutil.rmtree(output_dir / EXTRA_FOLDER, ignore_errors=True)


def ik_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None, calibration=None, sync=None,
           models=None):
    """Run the ik stage: inverse kinematics of every person row that has a model.

    videos       : not used (the stage reads pose3d_filt.h5); kept so that every stage has the same arguments
    output_dir   : absolute path of the run folder holding pose3d_filt.h5 and records/pose2d.json; its name is
                   the record's run_id. The stage writes ik.h5, ik_opensim/ and records/ik.json there, and
                   refuses if any of them already exists
    config       : dict with any of the DEFAULTS["ik"] parameters; None = all defaults
    device, workers, video_hashes, calibration, sync : not used (OpenSim runs on the CPU, one child process
                   per person, one after another; the stage reads no video, calibration or sync); kept so that
                   every stage has the same arguments
    models       : dict person row (int) -> absolute path of a model folder written by ik_scale_model (from
                   process_trial: the frozen copy in inputs/models/person<p>/); required, non-empty
    returns      : the RunRecord written. If the run fails after the folder checks: a "failed" record is
                   written, no ik.h5 and no ik_opensim/ are left, and the error is raised.
    """
    # videos, device, workers, video_hashes, calibration and sync are not used: see the docstring
    started = now()
    output_dir = _check_output_dir(output_dir)
    for name in (OUTPUT_FILE, RECORD_FILE, EXTRA_FOLDER):
        if (output_dir / name).exists():
            raise ValueError(f"ik: {output_dir / name} already exists; not overwriting")
    parameters = ik_parameters(config)
    models = _check_models_argument(models, "ik")
    (output_dir / "records").mkdir(exist_ok=True)

    run_id = output_dir.name                        # the run ID is the name of the run folder
    software = software_versions()
    files, fixed, qa, warnings, outputs, execution = {}, {}, {}, [], {}, {}
    fingerprint_value = None
    try:
        fingerprint_value, pose, binding, fixed = _fingerprint_and_inputs(output_dir, models, parameters, files)
        # Method step 1: the checks; then the person rows.
        check_binding_against_pose(binding, _keypoint_set(output_dir), pose.keypoint_names)
        records = {person: check_ik_scale_folder(folder, binding) for person, folder in models.items()}
        for person in models:
            if person >= pose.n_persons:
                raise ValueError(f"ik: a model is given for person row {person}, but "
                                 f"{output_dir / pose3d_filt_stage.OUTPUT_FILE} has {pose.n_persons} person rows")
        ik_index = [k for k, name in enumerate(pose.keypoint_names) if name in binding.ik_keypoints]
        execution = {"child_timeout_rule": CHILD_TIMEOUT_RULE,
                     "child_timeout_s": {f"person{person}": child_timeout_s(int(solved_frames(pose.state[:, person],
                                                                                               ik_index).sum()))
                                         for person in models}}
        with tempfile.TemporaryDirectory(prefix="go2kin_ik_") as workdir:
            result, solutions = compute_ik(pose, binding, models, parameters, fixed, workdir)
            qa = ik_qa(pose, result, binding, models, records, solutions, fixed, output_dir)
            write_ik(output_dir / OUTPUT_FILE, result)
            outputs = {"ik": {"file": OUTPUT_FILE, "sha256": sha256_file(output_dir / OUTPUT_FILE)}, "ik_opensim": {}}
            extra = output_dir / EXTRA_FOLDER
            extra.mkdir()
            for person, s in solutions.items():
                if not s["frames"].size:
                    continue
                mot, osim_file = opensim_file_names(person)
                write_ik_mot(extra / mot, s["frames"] / float(pose.fps), result.coordinate_names,
                             result.coordinate_kinds, s["coordinates"], name=f"ik_opensim_person{person}")
                shutil.copyfile(s["solved_model"], extra / osim_file)
                outputs["ik_opensim"][f"person{person}_mot"] = _file_entry(extra / mot)
                outputs["ik_opensim"][f"person{person}_osim"] = _file_entry(extra / osim_file)
        record = _record(run_id, "completed", started, files, outputs, parameters, fixed, software,
                         fingerprint_value, warnings, qa, execution)
        write_run_record(output_dir / RECORD_FILE, record)
    except BaseException as exc:
        warnings.append(f"{type(exc).__name__}: {exc}")
        # A failed run leaves no output beside its record. ik.h5 and ik_opensim/ did not exist on entry
        # (checked above, before the try), so these can only be this run's.
        outputs = {}
        _remove_outputs(output_dir)
        record = _record(run_id, "failed", started, files, outputs, parameters, fixed, software,
                         fingerprint_value, warnings, qa, execution)
        write_run_record(output_dir / RECORD_FILE, record)
        raise
    return record


def _record(run_id, status, started, files, outputs, parameters, fixed, software, fingerprint_value, warnings, qa,
            execution):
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
        execution=execution,
        warnings=warnings,
        qa=qa,
    )


# ---------------------------------------------------------------------------------------------
# The matching helper
# ---------------------------------------------------------------------------------------------

def ik_match_models(run_dir, model_dirs):
    """Which model folder belongs to which person row of a run (session 9f prompt). Not called by process_trial:
    the caller looks at the result and passes the assignment to process_trial as `models`.

    For each person: the median, over the frames where both keypoints are present, of each scaling pair's
    distance. For each model: the same pairs' measured_m from its ik_scale.json. The cost is the RMS of the
    differences over the pairs (ik_methods.model_match_cost). The assignment is one to one, with the lowest
    total cost (scipy.optimize.linear_sum_assignment); with more persons than models the persons left over get
    none. No cost limit. A person with no pair distance at all is left out.

    run_dir    : absolute path of a run folder that holds pose3d_filt.h5
    model_dirs : list of absolute paths of model folders (each checked with check_ik_scale_folder against the
                 binding its record names)
    returns    : {"assignment": {person row: model folder (str)}, "cost_m": {person row: {model folder: cost, metres,
                 or None when no pair is shared}}}
    """
    from scipy.optimize import linear_sum_assignment

    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        raise ValueError(f"ik_match_models: run_dir must be absolute, got {run_dir}")
    pose = read_pose3d_filt(run_dir / pose3d_filt_stage.OUTPUT_FILE)
    folders, model_pairs = [], []
    for folder in model_dirs:
        folder = Path(folder)
        if not folder.is_absolute():
            raise ValueError(f"ik_match_models: model folder must be absolute, got {folder}")
        record = read_ik_scale_record(folder / SCALE_RECORD_FILE)
        check_ik_scale_folder(folder, find_kinematic_binding(record["binding"]["name"]))
        folders.append(str(folder))
        model_pairs.append(_record_pairs(record))
    costs = {}
    for person in range(pose.n_persons):
        row = {}
        for folder, (pairs, measured) in zip(folders, model_pairs):
            medians = _person_pair_medians(pose, person, pairs)
            if not np.any(np.isfinite(medians)):
                row = None                                                     # no pair distance at all
                break
            row[folder] = model_match_cost(medians, measured)
        if row is not None:
            costs[person] = row
    persons = list(costs)
    assignment = {}
    if persons and folders:
        matrix = np.array([[costs[p][f] for f in folders] for p in persons], dtype=np.float64)   # (P', M), metres
        unusable = ~np.isfinite(matrix)
        # A pairing with no shared pair is never chosen if another exists; it is dropped below if it is.
        rows, cols = linear_sum_assignment(np.where(unusable, 1e9, matrix))
        assignment = {persons[r]: folders[c] for r, c in zip(rows, cols) if not unusable[r, c]}
    return {"assignment": dict(sorted(assignment.items())),
            "cost_m": {p: {f: _number_or_none(c) for f, c in row.items()} for p, row in costs.items()}}
