import copy
import re

import pytest

from go2kin_core.pipeline.fingerprint import fingerprint

BASE = dict(
    input_hashes={"cam01": "aa" * 32, "cam02": "bb" * 32},
    parameters={"detection_interval": 1, "detector_model": "https://x/det.zip", "pose_model": "https://x/pose.zip"},
    fixed={"box_expansion": 1.25},
    spec_version="0.1",
    model_hashes={"detector": "cc" * 32, "pose": "dd" * 32},
    library_versions={"rtmlib": "0.0.16", "onnxruntime": "1.20.1", "opencv": "4.10.0", "av": "18.1.1"},
)


def test_format():
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", fingerprint(**BASE))


def test_stable_for_same_inputs_and_key_order():
    reordered = copy.deepcopy(BASE)
    reordered["input_hashes"] = dict(reversed(list(BASE["input_hashes"].items())))
    reordered["library_versions"] = dict(reversed(list(BASE["library_versions"].items())))
    assert fingerprint(**BASE) == fingerprint(**copy.deepcopy(BASE)) == fingerprint(**reordered)


@pytest.mark.parametrize("arg, path, value", [
    ("input_hashes", "cam02", "ee" * 32),
    ("parameters", "detection_interval", 4),
    ("fixed", "box_expansion", 1.5),
    ("model_hashes", "pose", "ff" * 32),
    ("library_versions", "onnxruntime", "1.32.0"),
    ("library_versions", "opencv", "5.1.0"),
])
def test_changes_when_a_fingerprinted_input_changes(arg, path, value):
    changed = copy.deepcopy(BASE)
    changed[arg][path] = value
    assert fingerprint(**changed) != fingerprint(**BASE)


def test_changes_with_spec_version():
    assert fingerprint(**{**BASE, "spec_version": "0.2"}) != fingerprint(**BASE)


def test_nan_parameter_rejected():
    with pytest.raises(ValueError):
        fingerprint(**{**BASE, "parameters": {"x": float("nan")}})
