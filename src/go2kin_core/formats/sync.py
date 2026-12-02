"""sync.json: time offsets between cameras.

kind "go2kin.sync", schema_version "0.1".

Convention: time in camera k's video = common time + offsets_s[k]; common
time 0 = the reference camera's first frame.

Top-level fields (all required, no others): schema_version, kind, convention,
status, method, reference_camera, offsets_s, method_params, quality, provenance.

- status in {synced, failed, none}; method in {audio, light, v1_trimmed, hardware, supplied}.
- synced: offsets_s maps every camera ID to a finite offset (s); reference_camera
  is one of them and its offset is exactly 0.0.
- failed or none: offsets_s and reference_camera are null.
- method_params, quality, provenance: objects or null, not validated further.
  Provenance is a record only; no code reads it.
"""

from dataclasses import dataclass

from go2kin_core.formats._json import (
    DICT_SOURCE,
    SCHEMA_VERSION,
    check_camera_id,
    check_finite_number,
    check_header,
    check_keys,
    check_object,
    check_object_or_null,
    check_string,
    fail,
    load_json,
    write_json_atomic,
)

KIND = "go2kin.sync"
CONVENTION = (
    "time in camera k's video = common time + offsets_s[k]; "
    "common time 0 = reference camera's first frame"
)
STATUSES = ("synced", "failed", "none")
METHODS = ("audio", "light", "v1_trimmed", "hardware", "supplied")

_TOP_KEYS = ("schema_version", "kind", "convention", "status", "method", "reference_camera",
             "offsets_s", "method_params", "quality", "provenance")


@dataclass
class Sync:
    """Contents of a sync.json.

    status           : "synced", "failed" or "none"
    method           : how the offsets were obtained (see METHODS)
    reference_camera : camera ID whose first frame is common time 0; None if and only if not synced
    offsets_s        : dict camera ID -> offset (s), or None if not synced
    method_params, quality, provenance : free JSON objects or None
    """

    status: str
    method: str
    reference_camera: str | None
    offsets_s: dict | None
    method_params: dict | None = None
    quality: dict | None = None
    provenance: dict | None = None
    convention: str = CONVENTION


def sync_from_dict(d, source=DICT_SOURCE):
    """Validate a sync dict and return a Sync. Raises ValueError naming the field."""
    check_header(d, KIND, source)
    check_keys(d, _TOP_KEYS, source)
    convention = check_string(d["convention"], source, "convention")

    status = check_string(d["status"], source, "status")
    if status not in STATUSES:
        fail(source, "status", f"unknown status {status!r} (allowed: {list(STATUSES)})")
    method = check_string(d["method"], source, "method")
    if method not in METHODS:
        fail(source, "method", f"unknown method {method!r} (allowed: {list(METHODS)})")

    reference = d["reference_camera"]
    offsets_in = d["offsets_s"]
    if status == "synced":
        check_object(offsets_in, source, "offsets_s")
        if not offsets_in:
            fail(source, "offsets_s", "at least one camera is required when status is 'synced'")
        offsets = {}
        for cam_id, value in offsets_in.items():
            check_camera_id(cam_id, source, f"offsets_s.{cam_id}")
            offsets[cam_id] = check_finite_number(value, source, f"offsets_s.{cam_id}")
        check_camera_id(reference, source, "reference_camera")
        if reference not in offsets:
            fail(source, "reference_camera", f"{reference!r} has no entry in offsets_s")
        if offsets[reference] != 0.0:
            fail(source, f"offsets_s.{reference}",
                 f"the reference camera's offset must be exactly 0.0, got {offsets[reference]!r}")
    else:
        if offsets_in is not None:
            fail(source, "offsets_s", f"must be null when status is {status!r}")
        offsets = None
        if reference is not None:
            fail(source, "reference_camera", f"must be null when status is {status!r}")

    return Sync(
        status=status,
        method=method,
        reference_camera=reference,
        offsets_s=offsets,
        method_params=check_object_or_null(d["method_params"], source, "method_params"),
        quality=check_object_or_null(d["quality"], source, "quality"),
        provenance=check_object_or_null(d["provenance"], source, "provenance"),
        convention=convention,
    )


def sync_to_dict(sync):
    """Return the JSON-ready dict of a Sync, keys in schema order."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "convention": sync.convention,
        "status": sync.status,
        "method": sync.method,
        "reference_camera": sync.reference_camera,
        "offsets_s": None if sync.offsets_s is None else {k: float(v) for k, v in sync.offsets_s.items()},
        "method_params": sync.method_params,
        "quality": sync.quality,
        "provenance": sync.provenance,
    }


def read_sync(path):
    """Read and validate a sync.json file."""
    return sync_from_dict(load_json(path), source=str(path))


def write_sync(path, sync):
    """Validate and write a Sync to `path` atomically."""
    d = sync_to_dict(sync)
    sync_from_dict(d, source=str(path))  # never write a file the reader would reject
    write_json_atomic(path, d)
