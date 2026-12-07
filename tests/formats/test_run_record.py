import json

import pytest

from go2kin_core.formats.run_record import (
    RunRecord,
    read_run_record,
    run_record_from_dict,
    run_record_to_dict,
    write_run_record,
)

SHA = "cd" * 32


def make_record(**changes):
    fields = dict(
        stage="pose2d",
        spec_version="0.1",
        run_id="20261203T101500",
        status="completed",
        started_at="2026-12-03T10:15:00+10:30",
        finished_at="2026-12-03T10:16:30+10:30",
        duration_s=90.0,
        inputs={"videos": {"cam01": {"file": "trial_cam01.mp4", "sha256": SHA}},
                "calibration": {"file": "calibration.json", "sha256": SHA}},
        outputs={"pose2d": {"file": "pose2d.h5", "sha256": SHA}},
        parameters={"detection_interval": {"value": 1, "source": "default"},
                    "pose_model": {"value": "https://example.org/m.zip", "source": "user"}},
        fingerprint="sha256:" + SHA,
        fixed={"box_expansion": {"value": 1.25, "source": "rtmlib"}},
        models={"detector": {"sha256": SHA}},
        software={"python": "3.11.9"},
        execution={"device": "cpu", "workers": 1},
        warnings=[],
        qa={"cam01": {"frames": 10}},
    )
    fields.update(changes)
    return RunRecord(**fields)


def test_round_trip(tmp_path):
    record = make_record()
    write_run_record(tmp_path / "pose2d.json", record)
    assert read_run_record(tmp_path / "pose2d.json") == record
    data = json.loads((tmp_path / "pose2d.json").read_text(encoding="utf-8"))
    assert data["kind"] == "go2kin.run_record" and data["schema_version"] == "0.1"
    assert list(data)[:6] == ["schema_version", "kind", "stage", "spec_version", "run_id", "status"]


def test_failed_record_may_have_null_fingerprint():
    d = run_record_to_dict(make_record(status="failed", fingerprint=None, outputs={}, warnings=["cam01: boom"]))
    assert run_record_from_dict(d).fingerprint is None


def bad(pattern, **changes):
    d = run_record_to_dict(make_record())
    d.update(changes)
    with pytest.raises(ValueError, match=pattern):
        run_record_from_dict(d)


def test_rejects_wrong_kind():
    bad("kind: expected", kind="go2kin.sync")


def test_rejects_unknown_field():
    d = run_record_to_dict(make_record())
    d["notes"] = "x"
    with pytest.raises(ValueError, match="notes: unknown field"):
        run_record_from_dict(d)


def test_rejects_missing_field():
    d = run_record_to_dict(make_record())
    del d["qa"]
    with pytest.raises(ValueError, match="qa: missing required field"):
        run_record_from_dict(d)


def test_rejects_unknown_status():
    bad("status: expected one of", status="done")


def test_rejects_bad_timestamp():
    bad("started_at: not an ISO 8601 timestamp", started_at="yesterday")


def test_rejects_negative_duration():
    bad("duration_s: must be >= 0", duration_s=-1.0)


def test_rejects_empty_run_id():
    bad("run_id: must be a non-empty string", run_id="")


def test_rejects_null_fingerprint_when_completed():
    bad("fingerprint: may be null only when status is 'failed'", fingerprint=None)


def test_rejects_malformed_fingerprint():
    bad("fingerprint: expected 'sha256:'", fingerprint=SHA)


def test_rejects_input_with_folder():
    bad(r"inputs.videos.cam01.file: expected a file name without folder",
        inputs={"videos": {"cam01": {"file": "videos/trial_cam01.mp4", "sha256": SHA}}})


def test_rejects_input_with_path_key():
    bad(r"inputs.calibration.path: unknown field",
        inputs={"calibration": {"file": "a.json", "sha256": SHA, "path": "C:/x/a.json"}})


def test_rejects_group_member_that_is_not_a_file_entry():
    bad(r"inputs.videos.cam01.file: missing required field", inputs={"videos": {"cam01": {"name": "x"}}})


def test_rejects_bad_output_hash():
    bad(r"outputs.pose2d.sha256", outputs={"pose2d": {"file": "pose2d.h5", "sha256": "123"}})


def test_rejects_parameter_without_source():
    bad(r"parameters.detection_interval.source: missing", parameters={"detection_interval": {"value": 1}})


def test_rejects_unknown_parameter_source():
    bad(r"parameters.detection_interval.source: expected one of",
        parameters={"detection_interval": {"value": 1, "source": "config"}})


def test_rejects_warnings_not_strings():
    bad("warnings: expected a list of strings", warnings=[1])


@pytest.mark.parametrize("key", ["fixed", "models", "software", "execution", "qa"])
def test_rejects_non_object_blocks(key):
    bad(f"{key}: expected an object", **{key: []})
