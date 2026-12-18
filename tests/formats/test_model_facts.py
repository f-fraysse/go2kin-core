import copy
import json

import pytest

from go2kin_core.formats.model_facts import (
    find_model_facts,
    model_facts_from_dict,
    packaged_model_facts,
    read_model_facts,
)

DETECTOR_SHA = "8e9ea96a176bd48501eaaa77216e49ee30794d2f8ba80c7b9862beca4ea972da"       # YOLOX-x HumanArt
POSE_SHA = "21bdaefd1a9b7934160987e754d8eca191bc44cccbfa3ba2ef71142c6dd05a9a"           # RTMPose-x HALPE_26
DETECTOR_M_SHA = "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23"     # YOLOX-m HumanArt
POSE_M_SHA = "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf"         # RTMPose-m HALPE_26


def test_packaged_facts_load_and_validate():
    facts = {f.sha256: f for f in packaged_model_facts()}
    assert {sha: (f.role, f.input_size) for sha, f in facts.items()} == {
        DETECTOR_SHA: ("detector", (640, 640)),
        POSE_SHA: ("pose", (288, 384)),
        DETECTOR_M_SHA: ("detector", (640, 640)),
        POSE_M_SHA: ("pose", (192, 256)),
    }
    for f in facts.values():
        assert f.file.endswith(".onnx")
        assert f.facts_file == f.file[:-len(".onnx")] + ".json"


def test_pose_m_has_the_keypoints_of_pose_x():
    x, m = find_model_facts(POSE_SHA).data, find_model_facts(POSE_M_SHA).data
    for key in ("keypoint_set", "keypoint_names", "association_keypoints", "decoding"):
        assert m[key] == x[key]
    assert m["preprocessing"]["channel_order"]["value"].startswith("BGR")
    assert "to_rgb: true" in m["preprocessing"]["export_to_rgb"]["value"]


def test_detector_m_filtering_as_detector_x():
    x, m = find_model_facts(DETECTOR_SHA).data, find_model_facts(DETECTOR_M_SHA).data
    assert {k: e["value"] for k, e in m["filtering"].items()} == {k: e["value"] for k, e in x["filtering"].items()}
    assert {k: e["value"] for k, e in m["preprocessing"].items()} == {k: e["value"] for k, e in x["preprocessing"].items()}


def test_pose_facts_keypoints():
    pose = find_model_facts(POSE_SHA)
    assert pose.data["keypoint_set"] == "HALPE_26"
    names = pose.data["keypoint_names"]["value"]
    assert len(names) == 26
    assert names[0] == "nose" and names[-1] == "right_heel"


def test_detector_facts_filtering():
    det = find_model_facts(DETECTOR_SHA)
    filtering = det.data["filtering"]
    assert filtering["nms_branch"]["value"] == "graph"
    assert filtering["rtmlib_score_threshold"]["value"] == 0.3
    assert filtering["graph_max_boxes"]["value"] == 100


def test_detector_facts_preprocessing():
    pre = find_model_facts(DETECTOR_SHA).data["preprocessing"]
    assert pre["pad_value"]["value"] == 114
    assert pre["channel_order"]["value"].startswith("BGR")
    assert pre["normalisation"]["value"].startswith("none")
    assert all(entry["source"] for entry in pre.values())


def test_pose_facts_channel_order_and_export_notes():
    pre = find_model_facts(POSE_SHA).data["preprocessing"]
    assert pre["channel_order"]["value"].startswith("BGR")
    assert "to_rgb: true" in pre["export_to_rgb"]["value"]
    assert "[192, 256]" in pre["export_image_size_stale"]["value"]


def test_rejects_detector_without_preprocessing():
    d = _detector_dict()
    del d["preprocessing"]
    with pytest.raises(ValueError, match="preprocessing: missing required field"):
        model_facts_from_dict(d)


def test_find_by_hash():
    assert find_model_facts(DETECTOR_SHA).role == "detector"
    assert find_model_facts(POSE_SHA).role == "pose"


def test_unknown_hash_raises():
    with pytest.raises(ValueError, match="unknown model"):
        find_model_facts("0" * 64)


def _detector_dict():
    return copy.deepcopy(find_model_facts(DETECTOR_SHA).data)


def test_rejects_bad_sha256():
    d = _detector_dict()
    d["sha256"] = "ABC"
    with pytest.raises(ValueError, match="sha256"):
        model_facts_from_dict(d)


def test_rejects_unknown_role():
    d = _detector_dict()
    d["role"] = "tracker"
    with pytest.raises(ValueError, match="role"):
        model_facts_from_dict(d)


def test_rejects_unknown_key():
    d = _detector_dict()
    d["extra"] = 1
    with pytest.raises(ValueError, match="extra: unknown field"):
        model_facts_from_dict(d)


def test_rejects_constant_without_source():
    d = _detector_dict()
    d["filtering"]["rtmlib_score_threshold"] = {"value": 0.3}
    with pytest.raises(ValueError, match="filtering.rtmlib_score_threshold.source"):
        model_facts_from_dict(d)


ASSOCIATION_KEYPOINTS = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
                         "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
                         "right_ankle"]


def _pose_dict():
    return copy.deepcopy(find_model_facts(POSE_SHA).data)


def test_pose_facts_association_keypoints():
    entry = find_model_facts(POSE_SHA).data["association_keypoints"]
    assert entry["value"] == ASSOCIATION_KEYPOINTS
    assert entry["source"].startswith("ours:")


def test_rejects_pose_without_association_keypoints():
    d = _pose_dict()
    del d["association_keypoints"]
    with pytest.raises(ValueError, match="association_keypoints: missing required field"):
        model_facts_from_dict(d)


def test_rejects_fewer_than_three_association_keypoints():
    d = _pose_dict()
    d["association_keypoints"]["value"] = ["left_hip", "right_hip"]
    with pytest.raises(ValueError, match="association_keypoints.value: expected at least 3 names, got 2"):
        model_facts_from_dict(d)


def test_rejects_repeated_association_keypoint():
    d = _pose_dict()
    d["association_keypoints"]["value"] = ["left_hip", "right_hip", "left_knee", "left_hip"]
    with pytest.raises(ValueError, match="association_keypoints.value: name 'left_hip' is repeated"):
        model_facts_from_dict(d)


def test_rejects_unknown_association_keypoint_naming_the_file(tmp_path):
    d = _pose_dict()
    d["association_keypoints"]["value"] = ["left_hip", "right_hip", "left_pinky"]
    path = tmp_path / "pose_facts.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError) as info:
        read_model_facts(path)
    message = str(info.value)
    assert str(path) in message
    assert "association_keypoints.value: name 'left_pinky' is not in keypoint_names" in message


def test_rejects_wrong_kind():
    d = _detector_dict()
    d["kind"] = "go2kin.sync"
    with pytest.raises(ValueError, match="kind"):
        model_facts_from_dict(d)
