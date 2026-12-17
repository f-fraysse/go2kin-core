"""subject.json: the subject's anthropometrics, for the scaling step ik_scale_model (not a pipeline input).

kind "go2kin.subject", schema_version "0.1". Fields (all required, no others):
schema_version, kind, subject_id (non-empty string), height_m and mass_kg
(positive numbers or null). No other personal fields are allowed.
"""

from dataclasses import dataclass

from go2kin_core.formats._json import (
    DICT_SOURCE,
    SCHEMA_VERSION,
    check_finite_number,
    check_header,
    check_keys,
    check_string,
    fail,
    load_json,
    write_json_atomic,
)

KIND = "go2kin.subject"

_TOP_KEYS = ("schema_version", "kind", "subject_id", "height_m", "mass_kg")


@dataclass
class Subject:
    """Contents of a subject.json.

    subject_id : non-empty identifier (no names)
    height_m   : height, metres, or None
    mass_kg    : mass, kilograms, or None
    """

    subject_id: str
    height_m: float | None
    mass_kg: float | None


def _positive_or_null(value, source, field):
    if value is None:
        return None
    value = check_finite_number(value, source, field)
    if value <= 0:
        fail(source, field, f"must be positive or null, got {value!r}")
    return value


def subject_from_dict(d, source=DICT_SOURCE):
    """Validate a subject dict and return a Subject. Raises ValueError naming the field."""
    check_header(d, KIND, source)
    check_keys(d, _TOP_KEYS, source)
    subject_id = check_string(d["subject_id"], source, "subject_id")
    if not subject_id:
        fail(source, "subject_id", "must be a non-empty string")
    return Subject(
        subject_id=subject_id,
        height_m=_positive_or_null(d["height_m"], source, "height_m"),
        mass_kg=_positive_or_null(d["mass_kg"], source, "mass_kg"),
    )


def subject_to_dict(subject):
    """Return the JSON-ready dict of a Subject, keys in schema order."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "subject_id": subject.subject_id,
        "height_m": None if subject.height_m is None else float(subject.height_m),
        "mass_kg": None if subject.mass_kg is None else float(subject.mass_kg),
    }


def read_subject(path):
    """Read and validate a subject.json file."""
    return subject_from_dict(load_json(path), source=str(path))


def write_subject(path, subject):
    """Validate and write a Subject to `path` atomically."""
    d = subject_to_dict(subject)
    subject_from_dict(d, source=str(path))  # never write a file the reader would reject
    write_json_atomic(path, d)
