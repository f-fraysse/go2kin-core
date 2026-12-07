import copy

import pytest

from go2kin_core.formats.model_facts import (
    find_model_facts,
    model_facts_from_dict,
    packaged_model_facts,
)

DETECTOR_SHA = "8e9ea96a176bd48501eaaa77216e49ee30794d2f8ba80c7b9862beca4ea972da"
POSE_SHA = "21bdaefd1a9b7934160987e754d8eca191bc44cccbfa3ba2ef71142c6dd05a9a"


def test_packaged_facts_load_and_validate():
    facts = {f.role: f for f in packaged_model_facts()}
    assert set(facts) == {"detector", "pose"}
    assert facts["detector"].input_size == (640, 640)
    assert facts["pose"].input_size == (288, 384)
    for f in facts.values():
        assert f.file.endswith(".onnx")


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


def test_rejects_wrong_kind():
    d = _detector_dict()
    d["kind"] = "go2kin.sync"
    with pytest.raises(ValueError, match="kind"):
        model_facts_from_dict(d)
