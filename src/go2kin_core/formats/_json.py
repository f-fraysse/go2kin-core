"""Shared JSON I/O and validation helpers for the layer-2 formats (private).

Every format file is UTF-8 JSON, indented by 2, with keys in the order the
writer builds them, and is written atomically: a temporary file in the same
folder, then os.replace. Validation errors are ValueError messages of the form
"<file>: <field>: <problem>", so the reader of the message knows which file
and which field to fix.
"""

import json
import math
import os
import re
import tempfile
from pathlib import Path

SCHEMA_VERSION = "0.1"
CAMERA_ID_PATTERN = re.compile(r"^cam\d{2}$")
DICT_SOURCE = "<dict>"  # source label used when validating an in-memory dict


def load_json(path, object_pairs_hook=None):
    """Read a JSON file (UTF-8) and return the parsed value.

    object_pairs_hook : optional, passed to json.load (e.g. to reject repeated keys)
    """
    with open(Path(path), encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=object_pairs_hook)


def write_json_atomic(path, data):
    """Write `data` as UTF-8 JSON (indent=2, keys in insertion order) atomically.

    The content goes to a temporary file in the destination folder first, then
    replaces the destination with os.replace, so a reader never sees a
    half-written file.
    """
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def fail(source, field, problem):
    """Raise ValueError naming the file (or '<dict>') and the field."""
    raise ValueError(f"{source}: {field}: {problem}")


def check_object(value, source, field):
    """Require a JSON object (dict)."""
    if not isinstance(value, dict):
        fail(source, field, f"expected an object, got {type(value).__name__}")
    return value


def check_object_or_null(value, source, field):
    """Require a JSON object or null."""
    if value is not None:
        check_object(value, source, field)
    return value


def check_header(d, kind, source):
    """Check that `d` is an object with the expected `kind` and a known `schema_version`."""
    check_object(d, source, "<root>")
    for key in ("schema_version", "kind"):
        if key not in d:
            fail(source, key, "missing required field")
    if d["kind"] != kind:
        fail(source, "kind", f"expected {kind!r}, got {d['kind']!r}")
    if d["schema_version"] != SCHEMA_VERSION:
        fail(source, "schema_version", f"unknown version {d['schema_version']!r} (supported: {SCHEMA_VERSION!r})")


def check_keys(d, required, source, prefix=""):
    """Require exactly the keys in `required`: report the first missing or unknown key."""
    for key in required:
        if key not in d:
            fail(source, prefix + key, "missing required field")
    for key in d:
        if key not in required:
            fail(source, prefix + key, "unknown field")


def check_string(value, source, field, allow_null=False):
    """Require a string (or null when allowed)."""
    if value is None and allow_null:
        return value
    if not isinstance(value, str):
        fail(source, field, f"expected a string, got {type(value).__name__}")
    return value


def is_number(value):
    """True for int or float, excluding bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_finite_number(value, source, field):
    """Require a finite int or float (not bool); return it as float."""
    if not is_number(value):
        fail(source, field, f"expected a number, got {type(value).__name__}")
    if not math.isfinite(value):
        fail(source, field, f"expected a finite number, got {value!r}")
    return float(value)


def check_number_list(value, length, source, field):
    """Require a list of `length` finite numbers; return them as floats."""
    if not isinstance(value, list):
        fail(source, field, f"expected a list of {length} numbers, got {type(value).__name__}")
    if len(value) != length:
        fail(source, field, f"expected {length} values, got {len(value)}")
    return [check_finite_number(v, source, f"{field}[{i}]") for i, v in enumerate(value)]


def check_camera_id(value, source, field):
    """Require a camera ID string matching ^cam\\d{2}$."""
    check_string(value, source, field)
    if not CAMERA_ID_PATTERN.match(value):
        fail(source, field, f"camera ID {value!r} does not match ^cam\\d{{2}}$")
    return value
