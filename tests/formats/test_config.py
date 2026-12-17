import json
import re

import pytest

from go2kin_core.formats.config import config_from_dict, config_to_dict, read_config, write_config

EXAMPLE = {"pose2d": {"detection_interval": 4, "pose_model": "https://example.org/pose.zip"},
           "other": {"flag": True, "ratio": 0.5, "names": ["a", "b"], "sizes": [1, 2.5]}}


def write_text(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# --- valid files ----------------------------------------------------------------------------

def test_round_trip(tmp_path):
    path = tmp_path / "config.json"
    write_config(path, EXAMPLE)
    assert read_config(path) == EXAMPLE
    assert json.loads(path.read_text(encoding="utf-8")) == EXAMPLE
    assert config_from_dict(config_to_dict(EXAMPLE)) == EXAMPLE


def test_empty_config(tmp_path):
    assert read_config(write_text(tmp_path / "config.json", "{}")) == {}
    assert config_from_dict({}) == {}
    write_config(tmp_path / "written.json", {})
    assert (tmp_path / "written.json").read_text(encoding="utf-8") == "{}\n"


def test_empty_section(tmp_path):
    assert read_config(write_text(tmp_path / "config.json", '{"pose2d": {}}')) == {"pose2d": {}}


def test_from_dict_returns_a_copy():
    d = {"s": {"names": ["a"]}}
    out = config_from_dict(d)
    out["s"]["names"].append("b")
    assert d == {"s": {"names": ["a"]}}


# --- rejections: each names the file and the section or key ------------------------------------

def test_rejects_top_level_not_an_object(tmp_path):
    path = write_text(tmp_path / "config.json", '[{"pose2d": {}}]')
    with pytest.raises(ValueError, match=re.escape(f"{path}: <root>: expected an object")):
        read_config(path)


def test_rejects_section_not_an_object(tmp_path):
    path = write_text(tmp_path / "config.json", '{"pose2d": 4}')
    with pytest.raises(ValueError, match=re.escape(f"{path}: pose2d: expected an object")):
        read_config(path)


def test_rejects_null_value(tmp_path):
    path = write_text(tmp_path / "config.json", '{"pose2d": {"detection_interval": null}}')
    with pytest.raises(ValueError, match=re.escape(f"{path}: pose2d.detection_interval: null is not allowed: "
                                                   "remove the key to use its default")):
        read_config(path)


@pytest.mark.parametrize("value, field", [
    ({"nested": "a"}, "pose2d.x.nested: expected a finite number"),
    ({"nested": {"deeper": 1}}, "pose2d.x.nested: expected a finite number"),
    ({"nested": [1]}, "pose2d.x.nested: expected a finite number"),
    ({"nested": True}, "pose2d.x.nested: expected a finite number"),
    ({"nested": None}, "pose2d.x.nested: null is not allowed"),
    ({"nested": float("inf")}, "pose2d.x.nested: expected a finite number"),
    ([1, None], r"pose2d.x\[1\]: null is not allowed"),
    ([[1]], r"pose2d.x\[0\]: expected a string"),
    (float("nan"), "pose2d.x: expected a finite number"),
])
def test_rejects_value_of_another_type(value, field):
    with pytest.raises(ValueError, match=field):
        config_from_dict({"pose2d": {"x": value}})


def test_rejects_repeated_key_in_a_section(tmp_path):
    path = write_text(tmp_path / "config.json", '{"pose2d": {"detection_interval": 2, "detection_interval": 4}}')
    with pytest.raises(ValueError, match=re.escape(f"{path}: detection_interval: key repeated")):
        read_config(path)


def test_rejects_repeated_section(tmp_path):
    path = write_text(tmp_path / "config.json", '{"pose2d": {}, "pose2d": {"detection_interval": 4}}')
    with pytest.raises(ValueError, match=re.escape(f"{path}: pose2d: key repeated")):
        read_config(path)


def test_rejects_zero_byte_file(tmp_path):
    path = write_text(tmp_path / "config.json", "")
    with pytest.raises(ValueError, match=re.escape(str(path)) + ".*a config with no overrides contains {}"):
        read_config(path)


def test_rejects_invalid_json(tmp_path):
    path = write_text(tmp_path / "config.json", '{"pose2d": {"detection_interval": 4,}}')
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": not valid JSON.*contains {}"):
        read_config(path)


def test_writer_refuses_what_the_reader_rejects(tmp_path):
    with pytest.raises(ValueError, match="pose2d.x: null"):
        write_config(tmp_path / "config.json", {"pose2d": {"x": None}})
    assert not (tmp_path / "config.json").exists()


def test_an_object_of_numbers_is_a_value(tmp_path):
    config = {"ik": {"keypoint_weights": {"left_heel": 0, "right_heel": 0.5}}}
    write_config(tmp_path / "config.json", config)
    read = read_config(tmp_path / "config.json")
    assert read == config
    copy = config_from_dict(config)
    copy["ik"]["keypoint_weights"]["left_heel"] = 2                       # a copy, not the caller's dict
    assert config["ik"]["keypoint_weights"]["left_heel"] == 0
