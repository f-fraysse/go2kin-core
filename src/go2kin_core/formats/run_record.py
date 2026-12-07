"""Run record: the JSON written next to every stage output, saying how it was made.

kind "go2kin.run_record", schema_version "0.1". Top-level fields (all required, no others):

    schema_version, kind
    stage          string, e.g. "pose2d"
    spec_version   string, version of the stage's method specification
    run_id         string
    status         "completed" or "failed"
    started_at, finished_at   ISO 8601 timestamps
    duration_s     number >= 0, seconds
    inputs, outputs   objects: name -> {file, sha256}, or name -> group of such entries
                      (e.g. inputs.videos.cam01); file is a file name only (no folder),
                      so the run folder stays relocatable
    parameters     object: name -> {value, source}; source "default" or "user"
    fixed          object (stage-specific: fixed values of the method, with their sources)
    models         object (stage-specific: model facts)
    software       object (library versions)
    execution      object (device, workers, ...; never part of the fingerprint)
    fingerprint    "sha256:" + 64 hex, or null only when status is "failed"
    warnings       list of strings
    qa             object (stage-specific quality figures)

`fixed`, `models` and `qa` are validated only as objects.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime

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

KIND = "go2kin.run_record"
STATUSES = ("completed", "failed")
PARAMETER_SOURCES = ("default", "user")
FINGERPRINT_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_TOP_KEYS = ("schema_version", "kind", "stage", "spec_version", "run_id", "status", "started_at",
             "finished_at", "duration_s", "inputs", "outputs", "parameters", "fixed", "models",
             "software", "execution", "fingerprint", "warnings", "qa")


@dataclass
class RunRecord:
    """Contents of a run record (fields as in the module docstring)."""

    stage: str
    spec_version: str
    run_id: str
    status: str
    started_at: str
    finished_at: str
    duration_s: float
    inputs: dict
    outputs: dict
    parameters: dict
    fingerprint: str | None
    fixed: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    software: dict = field(default_factory=dict)
    execution: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    qa: dict = field(default_factory=dict)


def _check_timestamp(value, source, name):
    check_string(value, source, name)
    try:
        datetime.fromisoformat(value)
    except ValueError:
        fail(source, name, f"not an ISO 8601 timestamp: {value!r}")
    return value


def _check_file_entry(entry, source, prefix):
    check_keys(entry, ("file", "sha256"), source, prefix + ".")
    file = check_string(entry["file"], source, prefix + ".file")
    if not file or "/" in file or "\\" in file:
        fail(source, prefix + ".file", f"expected a file name without folder, got {file!r}")
    sha = check_string(entry["sha256"], source, prefix + ".sha256")
    if not SHA256_PATTERN.match(sha):
        fail(source, prefix + ".sha256", "expected 64 lower-case hexadecimal characters")


def _check_files(value, source, name):
    """name -> {file, sha256}, or name -> {member -> {file, sha256}} (one level of grouping)."""
    check_object(value, source, name)
    for key, entry in value.items():
        prefix = f"{name}.{key}"
        check_object(entry, source, prefix)
        if "file" in entry or "sha256" in entry:
            _check_file_entry(entry, source, prefix)
            continue
        for member, file_entry in entry.items():
            check_object(file_entry, source, f"{prefix}.{member}")
            _check_file_entry(file_entry, source, f"{prefix}.{member}")
    return value


def _check_parameters(value, source):
    check_object(value, source, "parameters")
    for key, entry in value.items():
        prefix = f"parameters.{key}"
        check_object(entry, source, prefix)
        check_keys(entry, ("value", "source"), source, prefix + ".")
        if entry["source"] not in PARAMETER_SOURCES:
            fail(source, prefix + ".source", f"expected one of {list(PARAMETER_SOURCES)}, got {entry['source']!r}")
    return value


def run_record_from_dict(d, source=DICT_SOURCE):
    """Validate a run record dict and return a RunRecord. Raises ValueError naming the field."""
    check_header(d, KIND, source)
    check_keys(d, _TOP_KEYS, source)
    for key in ("stage", "spec_version", "run_id"):
        if not check_string(d[key], source, key):
            fail(source, key, "must be a non-empty string")
    status = check_string(d["status"], source, "status")
    if status not in STATUSES:
        fail(source, "status", f"expected one of {list(STATUSES)}, got {status!r}")
    started_at = _check_timestamp(d["started_at"], source, "started_at")
    finished_at = _check_timestamp(d["finished_at"], source, "finished_at")
    duration = check_finite_number(d["duration_s"], source, "duration_s")
    if duration < 0:
        fail(source, "duration_s", f"must be >= 0, got {duration!r}")
    fingerprint = d["fingerprint"]
    if fingerprint is None:
        if status != "failed":
            fail(source, "fingerprint", "may be null only when status is 'failed'")
    elif not isinstance(fingerprint, str) or not FINGERPRINT_PATTERN.match(fingerprint):
        fail(source, "fingerprint", "expected 'sha256:' followed by 64 lower-case hexadecimal characters")
    warnings = d["warnings"]
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        fail(source, "warnings", "expected a list of strings")
    for key in ("fixed", "models", "software", "execution", "qa"):
        check_object(d[key], source, key)

    return RunRecord(
        stage=d["stage"],
        spec_version=d["spec_version"],
        run_id=d["run_id"],
        status=status,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=duration,
        inputs=_check_files(d["inputs"], source, "inputs"),
        outputs=_check_files(d["outputs"], source, "outputs"),
        parameters=_check_parameters(d["parameters"], source),
        fingerprint=fingerprint,
        fixed=d["fixed"],
        models=d["models"],
        software=d["software"],
        execution=d["execution"],
        warnings=list(warnings),
        qa=d["qa"],
    )


def run_record_to_dict(record):
    """Return the JSON-ready dict of a RunRecord, keys in schema order."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "stage": record.stage,
        "spec_version": record.spec_version,
        "run_id": record.run_id,
        "status": record.status,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "duration_s": float(record.duration_s),
        "inputs": record.inputs,
        "outputs": record.outputs,
        "parameters": record.parameters,
        "fixed": record.fixed,
        "models": record.models,
        "software": record.software,
        "execution": record.execution,
        "fingerprint": record.fingerprint,
        "warnings": list(record.warnings),
        "qa": record.qa,
    }


def read_run_record(path):
    """Read and validate a run record file."""
    return run_record_from_dict(load_json(path), source=str(path))


def write_run_record(path, record):
    """Validate and write a RunRecord to `path` atomically."""
    d = run_record_to_dict(record)
    run_record_from_dict(d, source=str(path))  # never write a file the reader would reject
    write_json_atomic(path, d)
