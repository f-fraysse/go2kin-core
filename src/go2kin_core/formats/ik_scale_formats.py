"""The model folder of the scaling step: model_scaled.osim, ik_scale_setup.xml and the record ik_scale.json.

Format page: docs/formats/ik_scale.md. The folder is written by pipeline/ik_scale_step.ik_scale_model
and read by the ik stage, which first calls check_ik_scale_folder.

ik_scale.json: kind "go2kin.ik_scale_record", schema_version "0.1". Fields (all required, no others),
in this order:

    schema_version, kind
    spec_version     non-empty string, version of the scaling step's method
    status           "completed" or "failed"
    started_at, finished_at   ISO 8601 timestamps; duration_s, number >= 0
    binding          {name, keypoint_set}: non-empty strings (keypoint_set null only when failed)
    inputs           {pose3d_filt, kinematic_model, markers, scaling_setup}: each {file (bare name), sha256},
                     or null only when failed (not reached); subject: {subject_id, mass_kg (> 0 or null)} or null
    outputs          {model, setup}: {file, sha256}, file model_scaled.osim / ik_scale_setup.xml. A completed
                     record holds both; a failed one holds no model, and the setup only if ScaleTool ran
    person           int >= 0, person row of pose3d_filt.h5
    frames           {first, last, fps}: common frames, inclusive (ints, 0 <= first <= last); fps > 0, null
                     only when failed
    fixed            name -> {value, source}
    measurements     name -> {pairs, factor, bodies}; pairs: non-empty list of {keypoints [a, b], frames_used
                     (int >= 0), measured_m, sd_m, model_m (> 0), ratio}; measured_m and ratio null exactly when
                     frames_used is 0; sd_m null exactly when frames_used < 2; factor > 0, null exactly when no
                     pair has a frame (only when failed); bodies: non-empty list of names. A completed record
                     holds at least one measurement
    factor_range     {min, max} of the factors, or null (only when failed)
    model_mass_kg    total mass of the scaled model (kg, > 0), null only when failed
    software         object (library versions)
    warnings         list of strings
    error            null when completed; "<ExceptionType>: <message>" when failed

Validation errors are ValueError "<file>: <field>: <problem>". The setup is written with ElementTree,
without OpenSim.
"""

import json
import math
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from go2kin_core.formats._json import (
    DICT_SOURCE,
    SCHEMA_VERSION,
    check_finite_number,
    check_header,
    check_keys,
    check_object,
    check_string,
    fail,
    load_json,
    write_json_atomic,
)
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.model_facts import SHA256_PATTERN

KIND = "go2kin.ik_scale_record"
STATUSES = ("completed", "failed")
RECORD_FILE = "ik_scale.json"            # the three files of a model folder
MODEL_FILE = "model_scaled.osim"
SETUP_FILE = "ik_scale_setup.xml"
UNASSIGNED = "Unassigned"                # OpenSim's value for "no file"

_TOP_KEYS = ("schema_version", "kind", "spec_version", "status", "started_at", "finished_at", "duration_s",
             "binding", "inputs", "outputs", "person", "frames", "fixed", "measurements", "factor_range",
             "model_mass_kg", "software", "warnings", "error")
INPUT_FILES = ("pose3d_filt", "kinematic_model", "markers", "scaling_setup")
_INPUT_KEYS = INPUT_FILES + ("subject",)
OUTPUT_FILES = {"model": MODEL_FILE, "setup": SETUP_FILE}
_PAIR_KEYS = ("keypoints", "frames_used", "measured_m", "sd_m", "model_m", "ratio")
_MEASUREMENT_KEYS = ("pairs", "factor", "bodies")


# ---- the record ----------------------------------------------------------------------------------

def _nonempty_string(value, source, field, allow_null=False):
    if value is None and allow_null:
        return None
    check_string(value, source, field)
    if not value.strip():
        fail(source, field, "expected a non-empty string")
    return value


def _int(value, source, field, lowest=0):
    if isinstance(value, bool) or not isinstance(value, int):
        fail(source, field, f"expected an integer, got {type(value).__name__}")
    if value < lowest:
        fail(source, field, f"must be >= {lowest}, got {value}")
    return value


def _positive(value, source, field, allow_null=False):
    if value is None and allow_null:
        return None
    value = check_finite_number(value, source, field)
    if value <= 0:
        fail(source, field, f"must be > 0, got {value!r}")
    return value


def _non_negative_or_null(value, source, field, null):
    """A finite number >= 0 when `null` is False; None when `null` is True."""
    if null:
        if value is not None:
            fail(source, field, f"must be null here, got {value!r}")
        return None
    if value is None:
        fail(source, field, "must be a number here, got null")
    value = check_finite_number(value, source, field)
    if value < 0:
        fail(source, field, f"must be >= 0, got {value!r}")
    return value


def _timestamp(value, source, field):
    check_string(value, source, field)
    try:
        datetime.fromisoformat(value)
    except ValueError:
        fail(source, field, f"not an ISO 8601 timestamp: {value!r}")


def _file_entry(entry, source, field, expected_file=None):
    check_object(entry, source, field)
    check_keys(entry, ("file", "sha256"), source, field + ".")
    name = _nonempty_string(entry["file"], source, field + ".file")
    if any(c in name for c in "/\\:"):
        fail(source, field + ".file", f"expected a file name without folder, got {name!r}")
    if expected_file is not None and name != expected_file:
        fail(source, field + ".file", f"expected {expected_file!r}, got {name!r}")
    check_string(entry["sha256"], source, field + ".sha256")
    if not SHA256_PATTERN.match(entry["sha256"]):
        fail(source, field + ".sha256", "expected 64 lower-case hexadecimal characters")


def _check_inputs(inputs, failed, source):
    check_object(inputs, source, "inputs")
    check_keys(inputs, _INPUT_KEYS, source, "inputs.")
    for name in INPUT_FILES:
        if inputs[name] is None:
            if not failed:
                fail(source, f"inputs.{name}", "may be null only when status is 'failed'")
            continue
        _file_entry(inputs[name], source, f"inputs.{name}")
    subject = inputs["subject"]
    if subject is not None:
        check_object(subject, source, "inputs.subject")
        check_keys(subject, ("subject_id", "mass_kg"), source, "inputs.subject.")
        _nonempty_string(subject["subject_id"], source, "inputs.subject.subject_id")
        _positive(subject["mass_kg"], source, "inputs.subject.mass_kg", allow_null=True)


def _check_outputs(outputs, failed, source):
    check_object(outputs, source, "outputs")
    for key in outputs:
        if key not in OUTPUT_FILES:
            fail(source, f"outputs.{key}", "unknown field")
        _file_entry(outputs[key], source, f"outputs.{key}", expected_file=OUTPUT_FILES[key])
    if failed and "model" in outputs:
        fail(source, "outputs.model", "a failed record names no model")
    if not failed:
        for key in OUTPUT_FILES:
            if key not in outputs:
                fail(source, f"outputs.{key}", "missing required field")


def _check_frames(frames, failed, source):
    check_object(frames, source, "frames")
    check_keys(frames, ("first", "last", "fps"), source, "frames.")
    first = _int(frames["first"], source, "frames.first")
    _int(frames["last"], source, "frames.last", lowest=first)
    _positive(frames["fps"], source, "frames.fps", allow_null=failed)


def _check_pair(pair, source, field):
    check_object(pair, source, field)
    check_keys(pair, _PAIR_KEYS, source, field + ".")
    keypoints = pair["keypoints"]
    if (not isinstance(keypoints, list) or len(keypoints) != 2
            or not all(isinstance(k, str) and k.strip() for k in keypoints) or keypoints[0] == keypoints[1]):
        fail(source, field + ".keypoints", f"expected two different keypoint names, got {keypoints!r}")
    n = _int(pair["frames_used"], source, field + ".frames_used")
    _non_negative_or_null(pair["measured_m"], source, field + ".measured_m", null=n == 0)
    _non_negative_or_null(pair["sd_m"], source, field + ".sd_m", null=n < 2)
    _positive(pair["model_m"], source, field + ".model_m")
    _non_negative_or_null(pair["ratio"], source, field + ".ratio", null=n == 0)
    return n


def _check_measurements(measurements, failed, source):
    check_object(measurements, source, "measurements")
    if not measurements and not failed:
        fail(source, "measurements", "a completed record holds at least one measurement")
    factors = []
    for name, m in measurements.items():
        field = f"measurements.{name}"
        check_object(m, source, field)
        check_keys(m, _MEASUREMENT_KEYS, source, field + ".")
        pairs = m["pairs"]
        if not isinstance(pairs, list) or not pairs:
            fail(source, field + ".pairs", "expected a non-empty list of pairs")
        frames = [_check_pair(p, source, f"{field}.pairs[{i}]") for i, p in enumerate(pairs)]
        bodies = m["bodies"]
        if not isinstance(bodies, list) or not bodies or not all(isinstance(b, str) and b.strip() for b in bodies):
            fail(source, field + ".bodies", "expected a non-empty list of body names")
        has_frame = any(n > 0 for n in frames)
        if m["factor"] is None:
            if has_frame:
                fail(source, field + ".factor", "is null, but a pair has frames")
            if not failed:
                fail(source, field + ".factor", "may be null only when status is 'failed'")
        else:
            if not has_frame:
                fail(source, field + ".factor", "is a number, but no pair has a frame")
            factors.append(_positive(m["factor"], source, field + ".factor"))
    return factors


def _check_factor_range(value, factors, failed, source):
    if value is None:
        if not failed:
            fail(source, "factor_range", "may be null only when status is 'failed'")
        return
    check_object(value, source, "factor_range")
    check_keys(value, ("min", "max"), source, "factor_range.")
    low = _positive(value["min"], source, "factor_range.min")
    high = _positive(value["max"], source, "factor_range.max")
    if factors and (low != min(factors) or high != max(factors)):
        fail(source, "factor_range", f"expected the min and max of the factors, {min(factors)!r} and "
                                     f"{max(factors)!r}, got {low!r} and {high!r}")


def ik_scale_record_from_dict(d, source=DICT_SOURCE):
    """Validate the contents of an ik_scale.json and return them. Raises ValueError naming the field."""
    check_header(d, KIND, source)
    check_keys(d, _TOP_KEYS, source)
    _nonempty_string(d["spec_version"], source, "spec_version")
    status = check_string(d["status"], source, "status")
    if status not in STATUSES:
        fail(source, "status", f"expected one of {list(STATUSES)}, got {status!r}")
    failed = status == "failed"
    _timestamp(d["started_at"], source, "started_at")
    _timestamp(d["finished_at"], source, "finished_at")
    if check_finite_number(d["duration_s"], source, "duration_s") < 0:
        fail(source, "duration_s", f"must be >= 0, got {d['duration_s']!r}")

    binding = check_object(d["binding"], source, "binding")
    check_keys(binding, ("name", "keypoint_set"), source, "binding.")
    _nonempty_string(binding["name"], source, "binding.name")
    _nonempty_string(binding["keypoint_set"], source, "binding.keypoint_set", allow_null=failed)

    _check_inputs(d["inputs"], failed, source)
    _check_outputs(d["outputs"], failed, source)
    _int(d["person"], source, "person")
    _check_frames(d["frames"], failed, source)
    fixed = check_object(d["fixed"], source, "fixed")
    for name, entry in fixed.items():
        check_object(entry, source, f"fixed.{name}")
        check_keys(entry, ("value", "source"), source, f"fixed.{name}.")
        _nonempty_string(entry["source"], source, f"fixed.{name}.source")
    factors = _check_measurements(d["measurements"], failed, source)
    _check_factor_range(d["factor_range"], factors, failed, source)
    _positive(d["model_mass_kg"], source, "model_mass_kg", allow_null=failed)
    check_object(d["software"], source, "software")
    warnings = d["warnings"]
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        fail(source, "warnings", "expected a list of strings")
    if failed:
        _nonempty_string(d["error"], source, "error")
    elif d["error"] is not None:
        fail(source, "error", "must be null when status is 'completed'")
    return d


def read_ik_scale_record(path):
    """Read and validate an ik_scale.json. Raises ValueError naming the file and the field."""
    try:
        d = load_json(path)
    except OSError as e:
        fail(path, "<file>", f"cannot be read ({e.strerror or e})")
    except json.JSONDecodeError as e:
        fail(path, "<json>", f"not valid JSON ({e})")
    return ik_scale_record_from_dict(d, source=str(path))


def write_ik_scale_record(path, record):
    """Validate a record dict and write it to `path` atomically (keys in the order given)."""
    ik_scale_record_from_dict(record, source=str(path))     # never write a file the reader would reject
    write_json_atomic(path, record)


# ---- the ScaleTool setup ---------------------------------------------------------------------------

def _set_text(parent, path, text, source):
    el = parent.find(path)
    if el is None:
        fail(source, path, "missing element")
    el.text = text


def write_ik_scale_setup(path, scaling_setup_file, measurement_factors, mass_kg, model_file, output_model_file):
    """Write the ScaleTool setup that applies one factor per measurement as manual scale factors.

    Starts from the binding's scaling setup (its measurements say which bodies each factor scales) and
    makes these changes: GenericModelMaker model_file = model_file and no marker set file; scaling_order
    manualScale and every measurement off; one Scale per BodyScale of each measurement (the measurement's
    factor on X, Y and Z, apply true), in file order; mass = mass_kg, or -1 (OpenSim leaves the mass
    unscaled) when mass_kg is None; output_model_file = output_model_file; the marker placer off; every
    other file Unassigned. Comments are kept; the file is UTF-8 with LF line endings.

    path                : the setup file to write
    scaling_setup_file  : the binding's scaling setup (read only)
    measurement_factors : measurement name -> factor (finite, > 0), one per measurement of the setup
    mass_kg             : subject mass (kg, > 0), or None
    model_file, output_model_file : bare file names, resolved by ScaleTool against the setup's folder
    """
    source = str(scaling_setup_file)
    for name in (model_file, output_model_file):
        if not name or any(c in name for c in "/\\:"):
            raise ValueError(f"write_ik_scale_setup: expected a bare file name, got {name!r}")
    if mass_kg is not None and (not math.isfinite(mass_kg) or mass_kg <= 0):
        raise ValueError(f"write_ik_scale_setup: mass_kg must be a positive number or None, got {mass_kg!r}")
    tree = ET.parse(scaling_setup_file, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    tool = tree.getroot().find("ScaleTool")
    if tool is None:
        fail(source, "ScaleTool", "missing element")

    _set_text(tool, "mass", "-1" if mass_kg is None else repr(float(mass_kg)), source)
    _set_text(tool, "GenericModelMaker/model_file", model_file, source)
    _set_text(tool, "GenericModelMaker/marker_set_file", UNASSIGNED, source)
    scaler = tool.find("ModelScaler")
    if scaler is None:
        fail(source, "ScaleTool/ModelScaler", "missing element")
    _set_text(scaler, "scaling_order", " manualScale", source)
    measurements = scaler.findall("MeasurementSet/objects/Measurement")
    names = [m.get("name") for m in measurements]
    if sorted(names) != sorted(measurement_factors):
        raise ValueError(f"write_ik_scale_setup: factors given for {sorted(measurement_factors)}, "
                         f"but {source} has the measurements {sorted(names)}")
    scales = scaler.find("ScaleSet/objects")
    if scales is None:
        fail(source, "ScaleTool/ModelScaler/ScaleSet/objects", "missing element")
    for el in list(scales):
        scales.remove(el)
    for measurement in measurements:
        factor = float(measurement_factors[measurement.get("name")])
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError(f"write_ik_scale_setup: measurement {measurement.get('name')!r}: factor must be a "
                             f"positive number, got {factor!r}")
        _set_text(measurement, "apply", "false", source)
        for body in measurement.findall("BodyScaleSet/objects/BodyScale"):
            scale = ET.SubElement(scales, "Scale")
            ET.SubElement(scale, "scales").text = f" {factor!r} {factor!r} {factor!r}"
            ET.SubElement(scale, "segment").text = body.get("name")
            ET.SubElement(scale, "apply").text = "true"
    for sub, text in (("marker_file", UNASSIGNED), ("output_model_file", output_model_file),
                      ("output_scale_file", UNASSIGNED)):
        _set_text(scaler, sub, text, source)
    placer = tool.find("MarkerPlacer")
    if placer is None:
        fail(source, "ScaleTool/MarkerPlacer", "missing element")
    _set_text(placer, "apply", "false", source)
    for sub in ("marker_file", "coordinate_file", "output_motion_file", "output_model_file", "output_marker_file"):
        _set_text(placer, sub, UNASSIGNED, source)

    ET.indent(tree, space="\t")
    data = ET.tostring(tree.getroot(), encoding="UTF-8", xml_declaration=True)
    Path(path).write_bytes(data.replace(b"\r\n", b"\n") + b"\n")


def read_setup_factors(path):
    """The manual scale factors of a ScaleTool setup: body -> (x, y, z), for the Scales with apply true."""
    root = ET.parse(path).getroot()
    factors = {}
    for scale in root.iter("Scale"):
        if (scale.findtext("apply") or "").strip().lower() == "true":
            factors[scale.findtext("segment").strip()] = tuple(float(v) for v in scale.findtext("scales").split())
    return factors


# ---- the folder check ---------------------------------------------------------------------------

def check_ik_scale_folder(folder, binding):
    """Check that a model folder holds a completed scaling of this binding's model, and return its record.

    Passes when: ik_scale.json is a valid record with status "completed"; its binding.name is the
    binding's name; its inputs.kinematic_model.sha256 is the SHA-256 the binding's binding.json gives
    its model; model_scaled.osim has the SHA-256 written in the record (outputs.model.sha256).

    folder  : path of the model folder
    binding : KinematicBinding (formats/kinematic_binding.py)
    returns : the record (dict)
    Raises ValueError "<folder>: <file>: <entry>: <problem>" at the first condition that fails.
    """
    folder = Path(folder)
    record_path = folder / RECORD_FILE
    try:
        record = read_ik_scale_record(record_path)
    except ValueError as e:
        raise ValueError(f"{folder}: {RECORD_FILE}: <record>: not a valid record ({e})") from None
    if record["status"] != "completed":
        raise ValueError(f"{folder}: {RECORD_FILE}: status: is {record['status']!r}, not 'completed'")
    if record["binding"]["name"] != binding.name:
        raise ValueError(f"{folder}: {RECORD_FILE}: binding.name: is {record['binding']['name']!r}, "
                         f"the binding is {binding.name!r}")
    expected = binding.data["kinematic_model"]["sha256"]
    recorded = record["inputs"]["kinematic_model"]["sha256"]
    if recorded != expected:
        raise ValueError(f"{folder}: {RECORD_FILE}: inputs.kinematic_model.sha256: is {recorded}, the model of "
                         f"binding {binding.name!r} has {expected}")
    model_path = folder / MODEL_FILE
    if not model_path.is_file():
        raise ValueError(f"{folder}: {MODEL_FILE}: <file>: missing")
    digest = sha256_file(model_path)
    if digest != record["outputs"]["model"]["sha256"]:
        raise ValueError(f"{folder}: {MODEL_FILE}: SHA-256: is {digest}, {RECORD_FILE} says "
                         f"{record['outputs']['model']['sha256']}")
    return record
