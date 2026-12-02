import json

import pytest

from go2kin_core.formats.subject import Subject, read_subject, subject_from_dict, subject_to_dict, write_subject

EXAMPLE = {"schema_version": "0.1", "kind": "go2kin.subject", "subject_id": "P2510", "height_m": 1.78, "mass_kg": 72.4}


def example():
    return dict(EXAMPLE)


def rejects(d, field):
    with pytest.raises(ValueError, match=field):
        subject_from_dict(d)


def test_dict_round_trip_is_identical():
    out = subject_to_dict(subject_from_dict(example()))
    assert out == EXAMPLE
    assert json.dumps(out) == json.dumps(EXAMPLE)


def test_file_round_trip(tmp_path):
    subject = subject_from_dict(example())
    path = tmp_path / "subject.json"
    write_subject(path, subject)
    assert read_subject(path) == subject


def test_null_height_and_mass():
    d = example()
    d.update(height_m=None, mass_kg=None)
    assert subject_from_dict(d) == Subject("P2510", None, None)


def test_rejects_extra_personal_field():
    d = example()
    d["initials"] = "FF"
    rejects(d, "initials: unknown")


def test_rejects_missing_field():
    d = example()
    del d["mass_kg"]
    rejects(d, "mass_kg: missing")


def test_rejects_empty_subject_id():
    d = example()
    d["subject_id"] = ""
    rejects(d, "subject_id")


def test_rejects_numeric_subject_id():
    d = example()
    d["subject_id"] = 56
    rejects(d, "subject_id")


@pytest.mark.parametrize("key", ["height_m", "mass_kg"])
@pytest.mark.parametrize("value", [0, -1.7, "1.78", float("nan"), True])
def test_rejects_bad_height_and_mass(key, value):
    d = example()
    d[key] = value
    rejects(d, key)


def test_rejects_unknown_kind():
    d = example()
    d["kind"] = "go2kin.person"
    rejects(d, "kind")


def test_rejects_unknown_schema_version():
    d = example()
    d["schema_version"] = "0"
    rejects(d, "schema_version")
