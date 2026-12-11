"""Model facts files: what go2kin-core knows about each ONNX model it runs.

Does not read the model directly. Reads a JSON facts file matched to the model by its hash.

The facts were read from the ONNX graph by tools/read_onnx_facts.py (hashes, inputs/outputs,
the detector's NMS) and from the rtmlib 0.0.16 source.

kind "go2kin.model_facts", schema_version "0.1". One file per model file, in the
package folder go2kin_core/models/, named after the model file (.onnx -> .json).
The facts were read from the ONNX graph by tools/read_onnx_facts.py and from the
rtmlib 0.0.16 source; every constant is stored as {"value", "source"}.

Top-level fields (all required, no others):
- common: schema_version, kind, name, role ("detector" or "pose"), url,
  url_source, file, sha256 (64 lower-case hex), input_size ({value: [width,
  height] px, source}), inputs and outputs (lists of {name, shape, dtype}, as
  read from the graph; a shape entry is an int or a symbolic dimension name).
- detector: preprocessing, filtering (objects).
- pose: preprocessing, decoding (objects), keypoint_set (string),
  keypoint_names ({value: list of strings, source}), association_keypoints
  ({value: list of names, source}: the keypoints the ids stage uses to associate
  and track people; at least 3 names, no repeats, each one in keypoint_names).
The filtering, preprocessing and decoding objects are records for the run
record and are validated only as objects of {value, source}.
"""

import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from go2kin_core.formats._json import (
    DICT_SOURCE,
    check_header,
    check_keys,
    check_object,
    check_string,
    fail,
    load_json,
)

KIND = "go2kin.model_facts"
ROLES = ("detector", "pose")
# Fewest association keypoints a pose model may list (session 4d prompt, Step 1):
# the ids stage triangulates and compares at least this many joints per person.
MIN_ASSOCIATION_KEYPOINTS = 3
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_COMMON_KEYS = ("schema_version", "kind", "name", "role", "url", "url_source", "file", "sha256",
                "input_size", "inputs", "outputs")
_ROLE_KEYS = {
    "detector": ("preprocessing", "filtering"),
    "pose": ("preprocessing", "decoding", "keypoint_set", "keypoint_names", "association_keypoints"),
}


@dataclass
class ModelFacts:
    """Contents of a model facts file.

    name, role, url, file : strings; role is "detector" or "pose"
    sha256     : SHA-256 of the .onnx file, lower-case hex
    input_size : (width, height), pixels
    inputs, outputs : lists of {name, shape, dtype} as read from the ONNX graph
    data       : the whole validated dict, as stored (for the run record)
    facts_file : name of the facts file it was read from, or None (built from a dict)
    """

    name: str
    role: str
    url: str
    file: str
    sha256: str
    input_size: tuple
    inputs: list
    outputs: list
    data: dict
    facts_file: str | None = None


def _check_value_source(value, source, field):
    check_object(value, source, field)
    check_keys(value, ("value", "source"), source, field + ".")
    check_string(value["source"], source, field + ".source")
    return value["value"]


def _check_io(value, source, field):
    if not isinstance(value, list) or not value:
        fail(source, field, "expected a non-empty list of {name, shape, dtype}")
    for i, entry in enumerate(value):
        prefix = f"{field}[{i}]"
        check_object(entry, source, prefix)
        check_keys(entry, ("name", "shape", "dtype"), source, prefix + ".")
        check_string(entry["name"], source, prefix + ".name")
        check_string(entry["dtype"], source, prefix + ".dtype")
        shape = entry["shape"]
        if not isinstance(shape, list) or not all(
                (isinstance(d, int) and not isinstance(d, bool)) or isinstance(d, str) for d in shape):
            fail(source, prefix + ".shape", "expected a list of ints or dimension names")
    return value


def _check_association_keypoints(value, keypoint_names, source):
    field = "association_keypoints.value"
    names = _check_value_source(value, source, "association_keypoints")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        fail(source, field, "expected a list of keypoint names")
    if len(names) < MIN_ASSOCIATION_KEYPOINTS:
        fail(source, field, f"expected at least {MIN_ASSOCIATION_KEYPOINTS} names, got {len(names)}")
    seen = set()
    for name in names:
        if name in seen:
            fail(source, field, f"name {name!r} is repeated")
        seen.add(name)
        if name not in keypoint_names:
            fail(source, field, f"name {name!r} is not in keypoint_names")


def model_facts_from_dict(d, source=DICT_SOURCE):
    """Validate a model facts dict and return a ModelFacts. Raises ValueError naming the field."""
    check_header(d, KIND, source)
    role = d.get("role")
    if role not in ROLES:
        fail(source, "role", f"expected one of {list(ROLES)}, got {role!r}")
    check_keys(d, _COMMON_KEYS + _ROLE_KEYS[role], source)
    for key in ("name", "url", "url_source", "file"):
        check_string(d[key], source, key)
    sha256 = check_string(d["sha256"], source, "sha256")
    if not SHA256_PATTERN.match(sha256):
        fail(source, "sha256", "expected 64 lower-case hexadecimal characters")
    size = _check_value_source(d["input_size"], source, "input_size")
    if (not isinstance(size, list) or len(size) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)):
        fail(source, "input_size.value", f"expected two positive integers [width, height], got {size!r}")
    inputs = _check_io(d["inputs"], source, "inputs")
    outputs = _check_io(d["outputs"], source, "outputs")

    blocks = ("preprocessing", "filtering") if role == "detector" else ("preprocessing", "decoding")
    for block in blocks:
        check_object(d[block], source, block)
        for key, entry in d[block].items():
            _check_value_source(entry, source, f"{block}.{key}")
    if role == "pose":
        check_string(d["keypoint_set"], source, "keypoint_set")
        names = _check_value_source(d["keypoint_names"], source, "keypoint_names")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            fail(source, "keypoint_names.value", "expected a non-empty list of strings")
        if len(set(names)) != len(names):
            fail(source, "keypoint_names.value", "duplicate names")
        _check_association_keypoints(d["association_keypoints"], names, source)

    return ModelFacts(name=d["name"], role=role, url=d["url"], file=d["file"], sha256=sha256,
                      input_size=(size[0], size[1]), inputs=inputs, outputs=outputs, data=d)


def read_model_facts(path):
    """Read and validate a model facts file."""
    facts = model_facts_from_dict(load_json(path), source=str(path))
    facts.facts_file = Path(path).name
    return facts


def packaged_model_facts():
    """All model facts files shipped in go2kin_core/models/, validated; returns a list of ModelFacts."""
    folder = resources.files("go2kin_core") / "models"
    facts = []
    for entry in sorted(folder.iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".json"):
            with resources.as_file(entry) as path:
                facts.append(read_model_facts(path))
    return facts


def find_model_facts(sha256):
    """The packaged facts of the model file with this SHA-256. Raises ValueError if none (unknown model)."""
    matches = [f for f in packaged_model_facts() if f.sha256 == sha256]
    if not matches:
        raise ValueError(f"no model facts file for a model with SHA-256 {sha256}: unknown model file")
    if len(matches) > 1:
        raise ValueError(f"several model facts files for SHA-256 {sha256}: {[m.file for m in matches]}")
    return matches[0]
