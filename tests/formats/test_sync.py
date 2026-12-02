import copy
import json

import pytest

from go2kin_core.formats.sync import read_sync, sync_from_dict, sync_to_dict, write_sync

EXAMPLE = {
    "schema_version": "0.1",
    "kind": "go2kin.sync",
    "convention": "time in camera k's video = common time + offsets_s[k]; common time 0 = reference camera's first frame",
    "status": "synced",
    "method": "light",
    "reference_camera": "cam02",
    "offsets_s": {"cam01": 0.02, "cam02": 0.0, "cam03": 0.03, "cam04": 0.04},
    "method_params": {"led_roi_px": {"cam01": [794, 823, 80, 80]}},
    "quality": None,
    "provenance": {"converted_from": "go2kin_v1", "source": "trial.json sync block",
                   "estimated_by": "go2kin v1 light_sync",
                   "source_offsets_frames": {"cam01": 2, "cam02": 0, "cam03": 3, "cam04": 4},
                   "source_fps": 100.0},
}


def example():
    return copy.deepcopy(EXAMPLE)


def rejects(d, field):
    with pytest.raises(ValueError, match=field):
        sync_from_dict(d)


def test_dict_round_trip_is_identical():
    out = sync_to_dict(sync_from_dict(example()))
    assert out == EXAMPLE
    assert json.dumps(out) == json.dumps(EXAMPLE)


def test_file_round_trip(tmp_path):
    sync = sync_from_dict(example())
    path = tmp_path / "sync.json"
    write_sync(path, sync)
    assert read_sync(path) == sync


@pytest.mark.parametrize("status", ["failed", "none"])
def test_unsynced_round_trip(status):
    d = example()
    d.update(status=status, offsets_s=None, reference_camera=None, method_params=None, provenance=None)
    assert sync_to_dict(sync_from_dict(d)) == d


def test_error_names_the_file(tmp_path):
    d = example()
    d["status"] = "maybe"
    path = tmp_path / "sync.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match=r"sync\.json: status"):
        read_sync(path)


def test_rejects_unknown_kind():
    d = example()
    d["kind"] = "go2kin.calibration"
    rejects(d, "kind")


def test_rejects_unknown_schema_version():
    d = example()
    d["schema_version"] = "1.0"
    rejects(d, "schema_version")


def test_rejects_missing_field():
    d = example()
    del d["quality"]
    rejects(d, "quality: missing")


def test_rejects_unknown_status():
    d = example()
    d["status"] = "partial"
    rejects(d, "status")


def test_rejects_unknown_method():
    d = example()
    d["method"] = "clap"
    rejects(d, "method")


def test_rejects_nonzero_reference_offset():
    d = example()
    d["offsets_s"]["cam02"] = 0.001
    rejects(d, r"offsets_s\.cam02")


def test_rejects_reference_without_offset():
    d = example()
    d["reference_camera"] = "cam05"
    rejects(d, "reference_camera")


def test_rejects_synced_without_offsets():
    d = example()
    d["offsets_s"] = None
    rejects(d, "offsets_s")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "0.02", None, True])
def test_rejects_non_finite_offset(value):
    d = example()
    d["offsets_s"]["cam01"] = value
    rejects(d, r"offsets_s\.cam01")


def test_rejects_bad_camera_id_in_offsets():
    d = example()
    d["offsets_s"]["GP1"] = 0.0
    rejects(d, "GP1")


@pytest.mark.parametrize("status", ["failed", "none"])
def test_rejects_unsynced_with_offsets(status):
    d = example()
    d["status"] = status
    rejects(d, "offsets_s")


@pytest.mark.parametrize("status", ["failed", "none"])
def test_rejects_unsynced_with_reference_camera(status):
    d = example()
    d.update(status=status, offsets_s=None)  # reference_camera stays "cam02"
    rejects(d, "reference_camera: must be null")


def test_rejects_synced_without_reference_camera():
    d = example()
    d["reference_camera"] = None
    rejects(d, "reference_camera")


@pytest.mark.parametrize("key", ["method_params", "quality", "provenance"])
def test_rejects_non_object_records(key):
    d = example()
    d[key] = "text"
    rejects(d, key)
