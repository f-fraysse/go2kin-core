"""The scaling step: scale a binding's kinematic model to one person -> a model folder (model_scaled.osim,
ik_scale_setup.xml, ik_scale.json).

A separate call, not a pipeline stage: process_trial does not run it, and the ik stage reads the
folder it writes (after check_ik_scale_folder). Format: docs/formats/ik_scale.md. Methods:
methods/ik_scale_methods.py. Fixed choices: FIXED["ik_scale"] in pipeline/method_parameters.py.

In order (session 9e prompt): check the binding against the pose data; measure the binding's keypoint
pairs over the frame range of one person of pose3d_filt.h5; measure the same pairs on the unscaled
model in its default pose; ratios and one factor per measurement; ScaleTool applies the factors as
manual scale factors (marker placement off); the total mass is set to the subject's when one is given;
the result is checked; the record is written.

OpenSim runs in a child process only (_opensim_child, the one place `opensim` is imported), whose
working folder is a temporary folder that holds everything OpenSim reads and writes: the model with the
binding's markers, the setup, ScaleTool's output and the JSON files of the exchange. So this process
never imports OpenSim, never has its working folder changed (OpenSim changes it while it loads a
model), OpenSim's console output reaches the caller only in the error of a failed call, and a crash of
OpenSim's Python bindings cannot take the caller down.

Entry point: ik_scale_model(run_dir, person, frames, output_dir, subject=None, binding="halpe26_rlu2023").
"""

import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import go2kin_core
from go2kin_core.formats._json import SCHEMA_VERSION
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ik_scale_formats import (
    KIND,
    MODEL_FILE,
    RECORD_FILE,
    SETUP_FILE,
    read_ik_scale_record,
    write_ik_scale_record,
    write_ik_scale_setup,
)
from go2kin_core.formats.kinematic_binding import BODY_SOCKET_PREFIX, check_binding_against_pose, find_kinematic_binding
from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt
from go2kin_core.formats.run_record import read_run_record
from go2kin_core.formats.subject import read_subject
from go2kin_core.methods.ik_scale_methods import pair_distance_statistics, pair_distances, scale_factors
from go2kin_core.pipeline import pose2d_stage, pose3d_filt_stage
from go2kin_core.pipeline.method_parameters import FIXED
from go2kin_core.pipeline.run_environment import distribution_version, git_state, now

STEP = "ik_scale"
SPEC_VERSION = "0.1"
OUTPUT_FILES = (MODEL_FILE, SETUP_FILE, RECORD_FILE)
GENERIC_MODEL_FILE = "model_generic.osim"   # in the temporary folder: the binding's model with the binding's markers
# Seconds; ours: a child process that has not finished by then is stopped and the call fails. Each child
# loads the model once or twice and runs ScaleTool once: about 2 s on the home machine.
CHILD_TIMEOUT_S = 600
# Lines of OpenSim's output put in the error of a failed child: enough for a traceback and ScaleTool's errors.
ERROR_LINES = 30


# ---------------------------------------------------------------------------------------------
# OpenSim, in a child process
# ---------------------------------------------------------------------------------------------

def _opensim_child(command, job_file):
    """Run one OpenSim job in this (child) process: the only function that imports opensim.

    command  : "prepare" (load the binding's model, replace its markers by the binding's, write it, report it)
               or "scale" (run ScaleTool on a setup, then load the model it wrote and report it)
    job_file : JSON file of the job's paths; the report is written to job["result"]
    The report: markers [[name, body, [x, y, z]]] (positions in ground in the default pose, metres),
    bodies {name: [[sx, sy, sz], ...]} (the scale_factors of each attached geometry), mass (kg).
    """
    import opensim as osim

    # Without this, OpenSim writes opensim.log into the folder of the first model it loads (it changes the
    # working folder while loading), e.g. into the package's binding folder.
    osim.Logger.removeFileSink()
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    if command == "prepare":
        model = osim.Model(job["model"])
        model.updMarkerSet().clearAndDestroy()
        markers = osim.MarkerSet(job["markers"])
        for i in range(markers.getSize()):
            model.addMarker(markers.get(i).clone())
        model.finalizeConnections()
        model.printToXML(job["output"])
    elif command == "scale":
        tool = osim.ScaleTool(job["setup"])
        tool.run()                    # returns False even when it succeeds (session 9a): judged by its output
        if not Path(job["output"]).is_file():
            raise RuntimeError(f"ScaleTool wrote no {job['output']}")
        model = osim.Model(job["output"])
    else:
        raise ValueError(f"unknown command {command!r}")

    state = model.initSystem()
    model.realizePosition(state)
    marker_set = model.getMarkerSet()
    markers = []
    for i in range(marker_set.getSize()):
        marker = marker_set.get(i)
        p = marker.getLocationInGround(state)
        markers.append([marker.getName(), marker.getParentFrameName(), [p.get(0), p.get(1), p.get(2)]])
    body_set = model.getBodySet()
    bodies = {}
    for i in range(body_set.getSize()):
        body = body_set.get(i)
        n = body.getPropertyByName("attached_geometry").size()
        factors = [body.get_attached_geometry(j).get_scale_factors() for j in range(n)]
        bodies[body.getName()] = [[v.get(0), v.get(1), v.get(2)] for v in factors]
    report = {"markers": markers, "bodies": bodies, "mass": model.getTotalMass(state)}
    Path(job["result"]).write_text(json.dumps(report), encoding="utf-8")


def _said(output):
    """What OpenSim said, for an error message: its error lines and the end of the output."""
    lines = [line for line in output.splitlines() if line.strip() and "couldn't find file" not in line.lower()]
    errors = [line for line in lines if "error" in line.lower() or "exception" in line.lower()]
    tail = lines[-ERROR_LINES:]
    return "\n".join(dict.fromkeys(errors[-ERROR_LINES:] + tail))   # errors first, no line twice


def _run_child(command, folder, job):
    """Run _opensim_child(command) in a child process whose working folder is `folder`; return its report.

    folder : absolute path of the temporary folder; job : dict of paths (the report goes to job["result"])
    Raises RuntimeError with what OpenSim said if the child fails or writes no report.
    """
    folder = Path(folder)
    job = dict(job, result=str(folder / f"{command}_result.json"))
    job_file = folder / f"{command}_job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    code = "import sys; from go2kin_core.pipeline.ik_scale_step import _opensim_child; _opensim_child(*sys.argv[1:])"
    try:
        result = subprocess.run([sys.executable, "-c", code, command, str(job_file)], cwd=folder,
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=CHILD_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"ik_scale: OpenSim {command} did not finish in {CHILD_TIMEOUT_S} s") from e
    result_file = Path(job["result"])
    if result.returncode != 0 or not result_file.is_file():
        raise RuntimeError(f"ik_scale: OpenSim {command} failed (exit code {result.returncode}). OpenSim said:\n"
                           f"{_said(result.stdout + result.stderr)}")
    return json.loads(result_file.read_text(encoding="utf-8"))


def model_marker_positions(binding):
    """Positions of the binding's markers on its unscaled model, in the default pose.

    binding : KinematicBinding
    returns : dict marker name -> float64 (3,), metres, OpenSim ground (Y up)
    """
    with tempfile.TemporaryDirectory(prefix="go2kin_ik_scale_") as folder:
        report = _prepare(binding, folder)
    return {name: np.array(position, dtype=np.float64) for name, _, position in report["markers"]}


def _prepare(binding, folder):
    """The "prepare" child: writes GENERIC_MODEL_FILE in `folder` and returns its report."""
    return _run_child("prepare", folder, {"model": str(binding.model_file), "markers": str(binding.markers_file),
                                          "output": str(Path(folder) / GENERIC_MODEL_FILE)})


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------

def _check_arguments(run_dir, person, frames, output_dir, subject, binding):
    """Refuse bad arguments and existing outputs before anything is written; returns the paths."""
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    for name, path in (("run_dir", run_dir), ("output_dir", output_dir)):
        if not path.is_absolute():
            raise ValueError(f"ik_scale: {name} must be an absolute path, got {path}")
    if subject is not None:
        subject = Path(subject)
        if not subject.is_absolute():
            raise ValueError(f"ik_scale: subject must be an absolute path or None, got {subject}")
    if isinstance(person, bool) or not isinstance(person, int) or person < 0:
        raise ValueError(f"ik_scale: person must be an integer >= 0, got {person!r}")
    if (not isinstance(frames, (tuple, list)) or len(frames) != 2
            or any(isinstance(f, bool) or not isinstance(f, int) for f in frames)
            or not 0 <= frames[0] <= frames[1]):
        raise ValueError(f"ik_scale: frames must be (first, last), integers with 0 <= first <= last, got {frames!r}")
    if not isinstance(binding, str) or not binding:
        raise ValueError(f"ik_scale: binding must be the name of a kinematic binding, got {binding!r}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"ik_scale: output_dir {output_dir} is not a folder")
    for name in OUTPUT_FILES:
        if (output_dir / name).exists():
            raise ValueError(f"ik_scale: {output_dir / name} already exists; not overwriting")
    return run_dir, output_dir, subject


def check_scaled_model(binding, body_factors, generic, scaled, mass_kg, tolerance):
    """Check the model ScaleTool wrote against what was asked (ours; session 9e prompt).

    binding      : KinematicBinding
    body_factors : body name -> factor applied (unitless)
    generic, scaled : reports of the "prepare" and "scale" children (the unscaled and the scaled model)
    mass_kg      : the subject's mass (kg), or None
    tolerance    : unitless for the factors, kg for the mass
    Raises ValueError naming the first difference: the markers are not exactly the binding's, each on its
    body; a body's geometry scale factors divided by the generic model's differ from its factor on any axis;
    the total mass differs from mass_kg.
    """
    expected = {m.name: BODY_SOCKET_PREFIX + m.body for m in binding.markers}
    found = {name: body for name, body, _ in scaled["markers"]}
    if len(scaled["markers"]) != len(found) or found != expected:
        raise ValueError(f"ik_scale: the scaled model's markers {sorted(found.items())} are not the binding's "
                         f"{sorted(expected.items())}")
    for body in binding.model_bodies:
        before, after = generic["bodies"].get(body), scaled["bodies"].get(body)
        if not before or not after or len(before) != len(after):
            raise ValueError(f"ik_scale: the scale factors of body {body!r} cannot be read from the models "
                             "(no attached geometry, or not the same geometry in both)")
        applied = np.array(after) / np.array(before)                       # (geometries, 3)
        if np.max(np.abs(applied - body_factors[body])) > tolerance:
            raise ValueError(f"ik_scale: body {body!r} is scaled by {applied.tolist()} in the scaled model, "
                             f"not by {body_factors[body]!r} (tolerance {tolerance})")
    if mass_kg is not None and abs(scaled["mass"] - mass_kg) > tolerance:
        raise ValueError(f"ik_scale: the scaled model's total mass is {scaled['mass']!r} kg, not the subject's "
                         f"{mass_kg!r} kg (tolerance {tolerance})")


# ---------------------------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------------------------

def _number_or_none(value):
    return None if not math.isfinite(value) else float(value)


def software_versions():
    """Versions for the record's `software` block (opensim from its distribution: it is not imported here)."""
    commit, dirty = git_state()
    return {"go2kin_core": go2kin_core.__version__, "git_commit": commit, "git_dirty": dirty,
            "python": platform.python_version(), "numpy": np.__version__,
            "opensim": distribution_version("opensim")}


def ik_scale_model(run_dir, person, frames, output_dir, subject=None, binding="halpe26_rlu2023"):
    """Scale a binding's kinematic model to one person of a run, and write the model folder.

    run_dir    : absolute path of a run folder that holds pose3d_filt.h5 and records/pose2d.json (the
                 pose model's keypoint set, which the binding check needs)
    person     : int, person row of pose3d_filt.h5
    frames     : (first, last), ints, common frames, both included
    output_dir : absolute path of the model folder; created if missing. It receives model_scaled.osim,
                 ik_scale_setup.xml and ik_scale.json, and the call refuses if any of the three exists
    subject    : absolute path of a subject.json, or None. Its mass, if it has one, becomes the scaled
                 model's total mass; otherwise the model keeps the generic mass and the record warns
    binding    : name of a packaged kinematic binding
    returns    : the record (dict), as read back from ik_scale.json. Bad arguments and existing outputs are
                 refused before anything is written. Any later failure writes a "failed" record, leaves no
                 model_scaled.osim, and raises.
    """
    run_dir, output_dir, subject_path = _check_arguments(run_dir, person, frames, output_dir, subject, binding)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = now()
    first, last = frames
    record = {
        "binding": {"name": binding, "keypoint_set": None},
        "inputs": {"pose3d_filt": None, "kinematic_model": None, "markers": None, "scaling_setup": None,
                   "subject": None},
        "outputs": {},
        "frames": {"first": first, "last": last, "fps": None},
        "measurements": {},
        "factor_range": None,
        "model_mass_kg": None,
        "warnings": [],
    }
    software = software_versions()
    try:
        _scale(run_dir, person, first, last, output_dir, subject_path, binding, record)
        result = _record("completed", started, person, software, record, error=None)
        write_ik_scale_record(output_dir / RECORD_FILE, result)
    except BaseException as exc:
        # A failed call leaves no model beside its record. model_scaled.osim did not exist on entry
        # (checked above), so this file can only be this call's.
        (output_dir / MODEL_FILE).unlink(missing_ok=True)
        record["outputs"].pop("model", None)
        write_ik_scale_record(output_dir / RECORD_FILE,
                              _record("failed", started, person, software, record, error=f"{type(exc).__name__}: {exc}"))
        raise
    return read_ik_scale_record(output_dir / RECORD_FILE)


def _file_entry(path):
    return {"file": Path(path).name, "sha256": sha256_file(path)}


def _scale(run_dir, person, first, last, output_dir, subject_path, binding_name, record):
    """The method; fills `record` as it goes, so that a failure records how far it got."""
    tolerance = FIXED[STEP]["check_tolerance"]["value"]
    inputs = record["inputs"]

    # The binding, the pose data and its keypoint set, the subject.
    binding = find_kinematic_binding(binding_name)
    record["binding"]["keypoint_set"] = binding.keypoint_set
    for name, path in (("kinematic_model", binding.model_file), ("markers", binding.markers_file),
                       ("scaling_setup", binding.scaling_setup_file)):
        inputs[name] = _file_entry(path)
    pose_path = run_dir / pose3d_filt_stage.OUTPUT_FILE
    pose2d_record_path = run_dir / pose2d_stage.RECORD_FILE
    for path in (pose_path, pose2d_record_path):
        if not path.is_file():
            raise ValueError(f"ik_scale: {path} not found")
    inputs["pose3d_filt"] = _file_entry(pose_path)
    pose = read_pose3d_filt(pose_path)
    record["frames"]["fps"] = float(pose.fps)
    keypoint_set = read_run_record(pose2d_record_path).models.get("pose", {}).get("keypoint_set")
    if not isinstance(keypoint_set, str):
        raise ValueError(f"ik_scale: {pose2d_record_path} has no models.pose.keypoint_set (the pose model's "
                         "keypoint set)")
    mass_kg = None
    if subject_path is not None:
        subject = read_subject(subject_path)
        inputs["subject"] = {"subject_id": subject.subject_id, "mass_kg": subject.mass_kg}
        mass_kg = subject.mass_kg

    # Method step 1: the binding against the pose data. Then the person row and the frame range.
    check_binding_against_pose(binding, keypoint_set, pose.keypoint_names)
    if person >= pose.n_persons:
        raise ValueError(f"ik_scale: person {person} is outside {pose_path}, which has {pose.n_persons} person rows")
    if last >= pose.n_frames:
        raise ValueError(f"ik_scale: frames {first} to {last} are outside {pose_path}, which has frames 0 to "
                         f"{pose.n_frames - 1}")

    # Method step 2: measure the pairs over the frame range.
    measurements = binding.measurements
    names = list(pose.keypoint_names)
    pairs = [pair for m in measurements for pair in m.pairs]
    pair_measurement = np.array([g for g, m in enumerate(measurements) for _ in m.pairs])        # (M,)
    pair_index = np.array([[names.index(a), names.index(b)] for a, b in pairs])                  # (M, 2)
    points = pose.points[first:last + 1, person]                                                # (F, K, 3), m
    state = pose.state[first:last + 1, person]                                                  # (F, K)
    frames_used, measured, sd = pair_distance_statistics(pair_distances(points, state, pair_index))
    for g, m in enumerate(measurements):
        if not np.any(frames_used[pair_measurement == g] > 0):
            raise ValueError(f"ik_scale: measurement {m.name!r}: no pair {m.pairs} has a frame with both keypoints "
                             f"in frames {first} to {last} of person {person}: it has no factor")

    with tempfile.TemporaryDirectory(prefix="go2kin_ik_scale_") as folder:
        folder = Path(folder)
        # Method step 3: the same pairs on the unscaled model, with the binding's markers, in its default pose.
        generic = _prepare(binding, folder)
        marker_names = [name for name, _, _ in generic["markers"]]
        positions = np.array([position for _, _, position in generic["markers"]])                # (K_m, 3), m
        model_index = np.array([[marker_names.index(a), marker_names.index(b)] for a, b in pairs])  # (M, 2)
        model = pair_distances(positions[None], np.ones((1, len(marker_names)), np.uint8), model_index)[0]  # (M,)

        # Method step 4: ratios and factors.
        ratio, factor = scale_factors(measured, model, pair_measurement, len(measurements))
        n_range = last - first + 1
        for g, m in enumerate(measurements):
            entries = []
            for i in np.flatnonzero(pair_measurement == g):
                a, b = pairs[i]
                entries.append({"keypoints": [a, b], "frames_used": int(frames_used[i]),
                                "measured_m": _number_or_none(measured[i]), "sd_m": _number_or_none(sd[i]),
                                "model_m": float(model[i]), "ratio": _number_or_none(ratio[i])})
                if frames_used[i] == 0:
                    record["warnings"].append(f"pair ({a}, {b}) of measurement {m.name!r} has no frame in frames "
                                              f"{first} to {last}: left out of the factor")
                elif frames_used[i] < n_range:
                    record["warnings"].append(f"pair ({a}, {b}) of measurement {m.name!r} has {int(frames_used[i])} "
                                              f"of the {n_range} frames of the range")
            record["measurements"][m.name] = {"pairs": entries, "factor": float(factor[g]), "bodies": list(m.bodies)}
        factors = {m.name: float(factor[g]) for g, m in enumerate(measurements)}
        record["factor_range"] = {"min": min(factors.values()), "max": max(factors.values())}

        # Method steps 5 and 6: ScaleTool applies the factors, and the mass if one is given.
        setup = folder / SETUP_FILE
        write_ik_scale_setup(setup, binding.scaling_setup_file, factors, mass_kg, GENERIC_MODEL_FILE, MODEL_FILE)
        read_by_scaletool = sha256_file(setup)
        try:
            scaled = _run_child("scale", folder, {"setup": SETUP_FILE, "output": str(folder / MODEL_FILE)})
        finally:
            shutil.copyfile(setup, output_dir / SETUP_FILE)          # the setup that ran, also when it failed
            record["outputs"]["setup"] = _file_entry(output_dir / SETUP_FILE)
        if record["outputs"]["setup"]["sha256"] != read_by_scaletool:
            raise RuntimeError(f"ik_scale: {output_dir / SETUP_FILE} differs from the setup ScaleTool read")

        # The result, checked; then the model joins the folder.
        body_factors = {body: factors[m.name] for m in measurements for body in m.bodies}
        check_scaled_model(binding, body_factors, generic, scaled, mass_kg, tolerance)
        if mass_kg is None:
            record["warnings"].append(f"no subject mass given: the scaled model keeps the generic model's total "
                                      f"mass, {generic['mass']:.3f} kg")
        record["model_mass_kg"] = float(scaled["mass"])
        shutil.copyfile(folder / MODEL_FILE, output_dir / MODEL_FILE)
        record["outputs"]["model"] = _file_entry(output_dir / MODEL_FILE)


def _record(status, started, person, software, record, error):
    """The record dict, keys in schema order (docs/formats/ik_scale.md)."""
    finished = now()
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "spec_version": SPEC_VERSION,
        "status": status,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "duration_s": (finished - started).total_seconds(),
        "binding": record["binding"],
        "inputs": record["inputs"],
        "outputs": {key: record["outputs"][key] for key in ("model", "setup") if key in record["outputs"]},
        "person": person,
        "frames": record["frames"],
        "fixed": {name: dict(entry) for name, entry in FIXED[STEP].items()},
        "measurements": record["measurements"],
        "factor_range": record["factor_range"],
        "model_mass_kg": record["model_mass_kg"],
        "software": software,
        "warnings": list(record["warnings"]),
        "error": error,
    }
