import json

import pytest

from go2kin_core.pipeline import config as config_module
from go2kin_core.pipeline.config import load_config, validate_config


def write_config_file(path, d):
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


@pytest.mark.parametrize("content", [{}, {"pose2d": {"detection_interval": 4}}])
def test_none_dict_and_path_give_the_same_result(tmp_path, content):
    path = write_config_file(tmp_path / "config.json", content)
    results = [validate_config(load_config(path)), validate_config(load_config(str(path))),
               validate_config(load_config(content))]
    if content == {}:
        results.append(validate_config(load_config(None)))
    assert all(r == results[0] for r in results)


def test_load_config_none_is_empty():
    assert load_config(None) == {}


def test_load_config_other_type_is_type_error():
    with pytest.raises(TypeError, match="expected None, a dict or a path"):
        load_config(42)


def test_load_config_relative_path_rejected():
    with pytest.raises(ValueError, match="must be absolute"):
        load_config("config.json")


def test_unknown_section_rejected():
    with pytest.raises(ValueError,
                       match=r"unknown sections \['not_a_stage'\] \(allowed: \['ids', 'ik', 'pose2d', 'pose3d', 'pose3d_filt'\]\)"):
        validate_config({"not_a_stage": {}})


def test_unknown_key_in_pose2d_rejected_by_the_stage_validator():
    with pytest.raises(ValueError, match=r"pose2d config: unknown keys \['tracking'\]"):
        validate_config(load_config({"pose2d": {"tracking": True}}))


def test_two_bad_sections_both_reported(monkeypatch):
    def fake_parameters(section):
        raise ValueError(f"fake config: bad value {section['x']!r}")

    monkeypatch.setitem(config_module.SECTION_VALIDATORS, "fake", fake_parameters)
    with pytest.raises(ValueError) as info:
        validate_config({"pose2d": {"detection_interval": 0}, "fake": {"x": 1}, "not_a_stage": {}})
    message = str(info.value)
    assert "3 error(s)" in message
    assert "pose2d config: detection_interval" in message
    assert "fake config: bad value 1" in message
    assert "unknown sections ['not_a_stage']" in message


def test_bad_pose3d_value_rejected_by_the_stage_validator():
    with pytest.raises(ValueError,
                       match=r"pose3d config: min_cameras_to_solve must be an integer of at least 2, got 1"):
        validate_config(load_config({"pose3d": {"min_cameras_to_solve": 1}}))


def test_the_old_pose3d_key_min_cameras_is_refused_like_any_unknown_key():
    # Renamed to min_cameras_to_solve on 17 Dec 2026 (session 7c), with no alias.
    with pytest.raises(ValueError, match=r"pose3d config: unknown keys \['min_cameras'\]"):
        validate_config(load_config({"pose3d": {"min_cameras": 3}}))


def test_source_user_for_present_keys_default_for_the_rest():
    pose2d = validate_config(load_config({"pose2d": {"detection_interval": 4}}))["pose2d"]
    assert pose2d["detection_interval"] == {"value": 4, "source": "user"}
    assert pose2d["detector_model"]["source"] == "default"
    assert pose2d["pose_model"]["source"] == "default"
    assert all(p["source"] == "default" for p in validate_config({})["pose2d"].values())
