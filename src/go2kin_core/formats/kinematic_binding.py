"""Kinematic bindings: the folder of files that binds a keypoint set to a kinematic model.

A binding is a folder holding binding.json and the four OpenSim files it names:
the model (.osim), the markers (one per keypoint, each fixed in a body of the
model), the scaling setup (the marker pairs and the bodies each measurement
scales) and the IK setup (one task per marker, plus coordinate tasks). The
files only make sense together: the markers name the model's bodies, the pairs
and tasks name the markers, and the markers are named after the keypoints of
one keypoint set. Format page: docs/formats/kinematic_binding.md.

binding.json: kind "go2kin.kinematic_binding", schema_version "0.1". Fields
(all required, no others):
- name, keypoint_set, keypoint_locations_source: non-empty strings.
- kinematic_model: {file (bare file name), sha256 (64 lower-case hex), source}.
- files: {markers, scaling_setup, ik_setup}, bare file names in the folder.
- ik_keypoints: non-empty list of the keypoint names that have a marker and an IK task.
- keypoints_without_task: {value: list of keypoint names (may be empty), source}.
No name is repeated within or across the two keypoint lists.

The OpenSim files are read with xml.etree.ElementTree, and only for what the
checks need; OpenSim itself is not imported. Shipped bindings live in the
package folder go2kin_core/kinematic_models/<folder>/ and are found by the
name written in their binding.json, not by the folder's name.

Two checks: check_kinematic_binding (the files against one another; run by the
loader, so a broken folder is never returned) and check_binding_against_pose
(the binding against the keypoint set and names of the pose data).
"""

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import NamedTuple

from go2kin_core.formats._json import (
    DICT_SOURCE,
    check_header,
    check_keys,
    check_object,
    check_string,
    fail,
    load_json,
)
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.model_facts import SHA256_PATTERN

KIND = "go2kin.kinematic_binding"
BINDING_FILE = "binding.json"          # the one file name a binding folder must use
PACKAGE_FOLDER = "kinematic_models"    # go2kin_core/kinematic_models/: the shipped bindings
BODY_SOCKET_PREFIX = "/bodyset/"       # a marker's socket_parent_frame names a body as /bodyset/<body>

_TOP_KEYS = ("schema_version", "kind", "name", "keypoint_set", "kinematic_model", "files", "ik_keypoints",
             "keypoints_without_task", "keypoint_locations_source")
_MODEL_KEYS = ("file", "sha256", "source")
_FILES_KEYS = ("markers", "scaling_setup", "ik_setup")


class Marker(NamedTuple):
    """One <Marker> of the markers file.

    name     : marker name, the keypoint's name
    body     : name of the parent body (socket_parent_frame /bodyset/<body>)
    location : (x, y, z) float, metres, in the parent body's coordinate system
    fixed    : the marker's fixed flag (OpenSim's marker placer moves it only if False)
    """

    name: str
    body: str
    location: tuple
    fixed: bool


class Measurement(NamedTuple):
    """One <Measurement> of the scaling setup's ModelScaler.

    name   : measurement name
    pairs  : list of (marker_a, marker_b) name pairs, in file order
    bodies : names of the bodies it scales (its BodyScales), in file order
    """

    name: str
    pairs: list
    bodies: list


class MarkerTask(NamedTuple):
    """One <IKMarkerTask> of the IK setup: name (the marker's) and weight (dimensionless)."""

    name: str
    weight: float


class CoordinateTask(NamedTuple):
    """One <IKCoordinateTask> of the IK setup.

    name       : the coordinate's name
    weight     : dimensionless
    value_type : as written: "default_value" (target = the coordinate's default in the model),
                 "manual_value" (target = value) or "from_file"
    value      : <value>, rad or m (the target when value_type is "manual_value")
    """

    name: str
    weight: float
    value_type: str
    value: float


@dataclass
class KinematicBinding:
    """A binding folder, read and checked against itself.

    name, keypoint_set     : from binding.json
    folder                 : absolute path of the binding folder
    model_file, markers_file, scaling_setup_file, ik_setup_file : absolute paths of the four files
    ik_keypoints           : keypoint names with a marker and an IK task, as in binding.json
    keypoints_without_task : keypoint names without a task, as in binding.json
    model_bodies           : body names of the model, in file order
    model_coordinates      : coordinate names of the model, in file order (joint by joint)
    markers                : list of Marker, in file order
    measurements           : list of Measurement, in file order
    marker_placer_apply    : the scaling setup's MarkerPlacer apply flag
    marker_tasks           : list of MarkerTask, in file order
    coordinate_tasks       : list of CoordinateTask, in file order
    data                   : the validated binding.json, as stored (for the run record)
    """

    name: str
    keypoint_set: str
    folder: Path
    model_file: Path
    markers_file: Path
    scaling_setup_file: Path
    ik_setup_file: Path
    ik_keypoints: list
    keypoints_without_task: list
    model_bodies: list
    model_coordinates: list
    markers: list
    measurements: list
    marker_placer_apply: bool
    marker_tasks: list
    coordinate_tasks: list
    data: dict


# ---- binding.json ------------------------------------------------------------------------------

def _check_nonempty_string(value, source, field):
    check_string(value, source, field)
    if not value.strip():
        fail(source, field, "expected a non-empty string")
    return value


def _check_bare_file_name(value, source, field):
    _check_nonempty_string(value, source, field)
    if any(c in value for c in "/\\:") or value in (".", ".."):
        fail(source, field, f"expected a bare file name in the binding folder, got {value!r}")
    return value


def _check_name_list(value, source, field, allow_empty):
    if not isinstance(value, list) or (not value and not allow_empty):
        fail(source, field, "expected a " + ("" if allow_empty else "non-empty ") + "list of keypoint names")
    seen = set()
    for i, name in enumerate(value):
        _check_nonempty_string(name, source, f"{field}[{i}]")
        if name in seen:
            fail(source, field, f"name {name!r} is repeated")
        seen.add(name)
    return value


def binding_json_from_dict(d, source=DICT_SOURCE):
    """Validate the contents of a binding.json and return them. Raises ValueError naming the field."""
    check_header(d, KIND, source)
    check_keys(d, _TOP_KEYS, source)
    for key in ("name", "keypoint_set", "keypoint_locations_source"):
        _check_nonempty_string(d[key], source, key)

    model = check_object(d["kinematic_model"], source, "kinematic_model")
    check_keys(model, _MODEL_KEYS, source, "kinematic_model.")
    _check_bare_file_name(model["file"], source, "kinematic_model.file")
    check_string(model["sha256"], source, "kinematic_model.sha256")
    if not SHA256_PATTERN.match(model["sha256"]):
        fail(source, "kinematic_model.sha256", "expected 64 lower-case hexadecimal characters")
    _check_nonempty_string(model["source"], source, "kinematic_model.source")

    files = check_object(d["files"], source, "files")
    check_keys(files, _FILES_KEYS, source, "files.")
    for key in _FILES_KEYS:
        _check_bare_file_name(files[key], source, f"files.{key}")

    ik_keypoints = _check_name_list(d["ik_keypoints"], source, "ik_keypoints", allow_empty=False)
    without = check_object(d["keypoints_without_task"], source, "keypoints_without_task")
    check_keys(without, ("value", "source"), source, "keypoints_without_task.")
    _check_nonempty_string(without["source"], source, "keypoints_without_task.source")
    names = _check_name_list(without["value"], source, "keypoints_without_task.value", allow_empty=True)
    for name in names:
        if name in ik_keypoints:
            fail(source, "keypoints_without_task.value", f"name {name!r} is also in ik_keypoints")
    return d


def read_binding_json(path):
    """Read and validate a binding.json. Raises ValueError naming the file and the field."""
    try:
        d = load_json(path)
    except OSError as e:
        fail(path, "<file>", f"cannot be read ({e.strerror or e})")
    except json.JSONDecodeError as e:
        fail(path, "<json>", f"not valid JSON ({e})")
    return binding_json_from_dict(d, source=str(path))


# ---- the OpenSim files -------------------------------------------------------------------------

def _parse_xml(path):
    """Root element of an XML file. Raises ValueError naming the file if it cannot be read or parsed."""
    try:
        return ET.parse(Path(path)).getroot()
    except OSError as e:
        fail(path, "<file>", f"cannot be read ({e.strerror or e})")
    except ET.ParseError as e:
        fail(path, "<xml>", f"not well-formed XML ({e})")


def _find(parent, path, source, where):
    """The first element at `path` under `parent`; ValueError naming the element if there is none."""
    el = parent.find(path)
    if el is None:
        fail(source, f"{where}/{path}", "missing element")
    return el


def _text(parent, path, source, where):
    """Stripped text of the element at `path` under `parent` (required)."""
    return (_find(parent, path, source, where).text or "").strip()


def _name(el, source, where):
    """The element's name attribute (required, non-empty)."""
    name = el.get("name")
    if not name:
        fail(source, f"{where}/{el.tag}", "missing name attribute")
    return name


def _number(text, source, where):
    try:
        value = float(text)
    except ValueError:
        fail(source, where, f"expected a number, got {text!r}")
    if not math.isfinite(value):
        fail(source, where, f"expected a finite number, got {text!r}")
    return value


def _flag(text, source, where):
    if text.lower() not in ("true", "false"):
        fail(source, where, f"expected true or false, got {text!r}")
    return text.lower() == "true"


def read_model_names(path):
    """Body and coordinate names of an OpenSim model file (.osim).

    path    : the .osim file
    returns : (bodies, coordinates), lists of names in file order; bodies from
              Model/BodySet, coordinates from Model/JointSet, joint by joint
    """
    root = _parse_xml(path)
    where = root.tag
    model = _find(root, "Model", path, where)
    bodies = _find(model, "BodySet/objects", path, f"{where}/Model")
    joints = _find(model, "JointSet/objects", path, f"{where}/Model")
    body_names = [_name(b, path, f"{where}/Model/BodySet/objects") for b in bodies.findall("Body")]
    coordinate_names = [_name(c, path, f"{where}/Model/JointSet/objects/*/coordinates")
                        for c in joints.findall("*/coordinates/Coordinate")]
    return body_names, coordinate_names


def read_markers(path):
    """The markers of an OpenSim marker set file, as a list of Marker in file order."""
    root = _parse_xml(path)
    objects = _find(root, "MarkerSet/objects", path, root.tag)
    markers = []
    for el in objects.findall("Marker"):
        name = _name(el, path, f"{root.tag}/MarkerSet/objects")
        where = f"{root.tag}/MarkerSet/objects/Marker[{name}]"
        frame = _text(el, "socket_parent_frame", path, where)
        body = frame[len(BODY_SOCKET_PREFIX):]
        if not frame.startswith(BODY_SOCKET_PREFIX) or not body or "/" in body:
            fail(path, f"{where}/socket_parent_frame", f"expected {BODY_SOCKET_PREFIX}<body>, got {frame!r}")
        values = _text(el, "location", path, where).split()
        if len(values) != 3:
            fail(path, f"{where}/location", f"expected 3 numbers, got {len(values)}")
        location = tuple(_number(v, path, f"{where}/location") for v in values)
        fixed = _flag(_text(el, "fixed", path, where), path, f"{where}/fixed")
        markers.append(Marker(name=name, body=body, location=location, fixed=fixed))
    return markers


def read_scaling_setup(path):
    """The measurements and the marker placer's apply flag of an OpenSim scaling setup.

    returns : (measurements, marker_placer_apply); measurements is a list of
              Measurement read from ScaleTool/ModelScaler/MeasurementSet, in file order
    """
    root = _parse_xml(path)
    where = f"{root.tag}/ScaleTool"
    tool = _find(root, "ScaleTool", path, root.tag)
    objects = _find(tool, "ModelScaler/MeasurementSet/objects", path, where)
    measurements = []
    for el in objects.findall("Measurement"):
        name = _name(el, path, f"{where}/ModelScaler/MeasurementSet/objects")
        m_where = f"{where}/ModelScaler/MeasurementSet/objects/Measurement[{name}]"
        pairs = []
        pair_objects = _find(el, "MarkerPairSet/objects", path, m_where)
        for i, pair in enumerate(pair_objects.findall("MarkerPair")):
            p_where = f"{m_where}/MarkerPairSet/objects/MarkerPair[{i}]"
            names = _text(pair, "markers", path, p_where).split()
            if len(names) != 2:
                fail(path, f"{p_where}/markers", f"expected two marker names, got {names}")
            pairs.append((names[0], names[1]))
        body_objects = _find(el, "BodyScaleSet/objects", path, m_where)
        bodies = [_name(b, path, f"{m_where}/BodyScaleSet/objects") for b in body_objects.findall("BodyScale")]
        measurements.append(Measurement(name=name, pairs=pairs, bodies=bodies))
    apply = _flag(_text(tool, "MarkerPlacer/apply", path, where), path, f"{where}/MarkerPlacer/apply")
    return measurements, apply


def read_ik_setup(path):
    """The tasks of an OpenSim IK setup (InverseKinematicsTool/IKTaskSet).

    returns : (marker_tasks, coordinate_tasks), lists of MarkerTask and CoordinateTask in file order
    """
    root = _parse_xml(path)
    where = f"{root.tag}/InverseKinematicsTool"
    tool = _find(root, "InverseKinematicsTool", path, root.tag)
    objects = _find(tool, "IKTaskSet/objects", path, where)
    marker_tasks, coordinate_tasks = [], []
    for el in objects:
        name = _name(el, path, f"{where}/IKTaskSet/objects")
        t_where = f"{where}/IKTaskSet/objects/{el.tag}[{name}]"
        weight = _number(_text(el, "weight", path, t_where), path, f"{t_where}/weight")
        if el.tag == "IKMarkerTask":
            marker_tasks.append(MarkerTask(name=name, weight=weight))
        elif el.tag == "IKCoordinateTask":
            value_type = _text(el, "value_type", path, t_where)
            value = _number(_text(el, "value", path, t_where), path, f"{t_where}/value")
            coordinate_tasks.append(CoordinateTask(name=name, weight=weight, value_type=value_type, value=value))
        else:
            fail(path, t_where, "unknown task: expected IKMarkerTask or IKCoordinateTask")
    return marker_tasks, coordinate_tasks


# ---- the checks ----------------------------------------------------------------------------------

def _refuse(binding, file, entry, problem):
    """Raise ValueError naming the binding, the file and the entry."""
    raise ValueError(f"kinematic binding {binding.name!r}: {file}: {entry}: {problem}")


def check_kinematic_binding(binding):
    """Check that the files of a binding belong together (rules 1 to 4 of docs/formats/kinematic_binding.md).

    1. The .osim file has the SHA-256 written in binding.json.
    2. The markers are exactly the names of ik_keypoints, none repeated; every marker's
       parent body is a body of the model.
    3. Every pair of the scaling setup uses two different markers of the set; every body it
       scales is a body of the model; every body of the model is scaled by exactly one measurement.
    4. Every marker task of the IK setup names a marker of the set, and every marker has exactly
       one task; every coordinate task names a coordinate of the model.

    binding : KinematicBinding
    Raises ValueError naming the binding, the file and the entry at the first broken rule.
    """
    model = binding.model_file.name
    markers_file = binding.markers_file.name
    scaling_file = binding.scaling_setup_file.name
    ik_file = binding.ik_setup_file.name
    bodies = set(binding.model_bodies)

    # 1. the model file is the one binding.json names
    expected = binding.data["kinematic_model"]["sha256"]
    digest = sha256_file(binding.model_file)
    if digest != expected:
        _refuse(binding, model, "SHA-256", f"is {digest}, {BINDING_FILE} says {expected}")

    # 2. markers: exactly ik_keypoints, each on a body of the model
    markers = set()
    for marker in binding.markers:
        entry = f"marker {marker.name!r}"
        if marker.name in markers:
            _refuse(binding, markers_file, entry, "is repeated")
        markers.add(marker.name)
        if marker.name not in binding.ik_keypoints:
            _refuse(binding, markers_file, entry, f"is not in ik_keypoints of {BINDING_FILE}")
        if marker.body not in bodies:
            _refuse(binding, markers_file, entry, f"parent body {marker.body!r} is not a body of {model}")
    for name in binding.ik_keypoints:
        if name not in markers:
            _refuse(binding, markers_file, f"marker {name!r}", f"is missing: {name!r} is in ik_keypoints of {BINDING_FILE}")

    # 3. scaling: pairs of two different markers; each body of the model scaled by exactly one measurement
    scaled_by = {}
    for measurement in binding.measurements:
        for a, b in measurement.pairs:
            entry = f"measurement {measurement.name!r}: pair ({a}, {b})"
            if a == b:
                _refuse(binding, scaling_file, entry, "uses the same marker twice")
            for name in (a, b):
                if name not in markers:
                    _refuse(binding, scaling_file, entry, f"marker {name!r} is not a marker of {markers_file}")
        for body in measurement.bodies:
            if body not in bodies:
                _refuse(binding, scaling_file, f"measurement {measurement.name!r}: body {body!r}",
                        f"is not a body of {model}")
            scaled_by.setdefault(body, []).append(measurement.name)
    for body in binding.model_bodies:
        by = scaled_by.get(body, [])
        if len(by) != 1:
            problem = "is scaled by no measurement" if not by else f"is scaled by {len(by)} measurements: {by}"
            _refuse(binding, scaling_file, f"body {body!r}", problem)

    # 4. IK tasks: one per marker; coordinate tasks on coordinates of the model
    n_tasks = {}
    for task in binding.marker_tasks:
        if task.name not in markers:
            _refuse(binding, ik_file, f"marker task {task.name!r}", f"names no marker of {markers_file}")
        n_tasks[task.name] = n_tasks.get(task.name, 0) + 1
    for marker in binding.markers:
        n = n_tasks.get(marker.name, 0)
        if n != 1:
            _refuse(binding, ik_file, f"marker {marker.name!r}",
                    "has no marker task" if n == 0 else f"has {n} marker tasks")
    coordinates = set(binding.model_coordinates)
    for task in binding.coordinate_tasks:
        if task.name not in coordinates:
            _refuse(binding, ik_file, f"coordinate task {task.name!r}", f"is not a coordinate of {model}")


def check_binding_against_pose(binding, keypoint_set, keypoint_names):
    """Check that a binding fits the pose data (rules 5 and 6 of docs/formats/kinematic_binding.md).

    5. The binding's keypoint_set equals the pose model's.
    6. Every name of ik_keypoints is a keypoint of the pose file, and every keypoint of the pose
       file is in ik_keypoints or in keypoints_without_task.

    binding        : KinematicBinding
    keypoint_set   : str, keypoint set of the pose model (its model facts' keypoint_set)
    keypoint_names : sequence of str, keypoint names of the pose file, in its order
    Raises ValueError naming the binding, binding.json and the entry at the first broken rule.
    """
    if binding.keypoint_set != keypoint_set:
        _refuse(binding, BINDING_FILE, "keypoint_set",
                f"{binding.keypoint_set!r} does not match the pose model's {keypoint_set!r}")
    pose_names = [str(n) for n in keypoint_names]
    for name in binding.ik_keypoints:
        if name not in pose_names:
            _refuse(binding, BINDING_FILE, f"ik_keypoints: {name!r}", "is not a keypoint of the pose file")
    known = set(binding.ik_keypoints) | set(binding.keypoints_without_task)
    for name in pose_names:
        if name not in known:
            _refuse(binding, BINDING_FILE, f"keypoint {name!r} of the pose file",
                    "is in neither ik_keypoints nor keypoints_without_task")


# ---- loading and finding -----------------------------------------------------------------------

def load_kinematic_binding(folder):
    """Read the binding in `folder` (its binding.json and the four files it names) and check it.

    folder  : path of the binding folder
    returns : KinematicBinding
    Raises ValueError naming the file and the entry if a file is missing or malformed.
    """
    folder = Path(folder).resolve()
    data = read_binding_json(folder / BINDING_FILE)
    files = data["files"]
    model_file = folder / data["kinematic_model"]["file"]
    markers_file = folder / files["markers"]
    scaling_setup_file = folder / files["scaling_setup"]
    ik_setup_file = folder / files["ik_setup"]
    bodies, coordinates = read_model_names(model_file)
    measurements, marker_placer_apply = read_scaling_setup(scaling_setup_file)
    marker_tasks, coordinate_tasks = read_ik_setup(ik_setup_file)
    binding = KinematicBinding(
        name=data["name"], keypoint_set=data["keypoint_set"], folder=folder,
        model_file=model_file, markers_file=markers_file, scaling_setup_file=scaling_setup_file,
        ik_setup_file=ik_setup_file, ik_keypoints=list(data["ik_keypoints"]),
        keypoints_without_task=list(data["keypoints_without_task"]["value"]),
        model_bodies=bodies, model_coordinates=coordinates, markers=read_markers(markers_file),
        measurements=measurements, marker_placer_apply=marker_placer_apply,
        marker_tasks=marker_tasks, coordinate_tasks=coordinate_tasks, data=data)
    check_kinematic_binding(binding)
    return binding


def packaged_bindings_folder():
    """Absolute path of go2kin_core/kinematic_models/, the folder of the shipped bindings."""
    folder = resources.files("go2kin_core") / PACKAGE_FOLDER
    if not isinstance(folder, Path):
        # go2kin_core is installed as plain files (editable or wheel); a zipped install is not supported
        raise ValueError(f"the package folder {PACKAGE_FOLDER} is not on the file system: {folder}")
    return folder


def find_kinematic_binding(name):
    """The shipped binding whose binding.json has this name, loaded and checked.

    Raises ValueError if no shipped binding has that name (unknown binding) or several do.
    """
    root = packaged_bindings_folder()
    matches = [sub for sub in sorted(root.iterdir())
               if (sub / BINDING_FILE).is_file() and read_binding_json(sub / BINDING_FILE)["name"] == name]
    if not matches:
        raise ValueError(f"no kinematic binding named {name!r} in {root}: unknown binding")
    if len(matches) > 1:
        raise ValueError(f"several kinematic bindings named {name!r} in {root}: {[m.name for m in matches]}")
    return load_kinematic_binding(matches[0])
