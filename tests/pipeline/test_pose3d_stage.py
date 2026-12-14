"""The pose3d stage."""

import pytest

from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.pose3d_stage import pose3d_parameters


# --- config ---------------------------------------------------------------------------------------

def test_pose3d_parameters_defaults_and_user_values():
    p = pose3d_parameters({"min_cameras": 2})
    assert p["min_cameras"] == {"value": 2, "source": "user"}
    assert p["residual_threshold_m"] == {"value": 0.100, "source": "default"}
    assert set(p) == set(DEFAULTS["pose3d"]) == {"residual_threshold_m", "min_cameras"}
    assert pose3d_parameters(None) == pose3d_parameters({})
    assert pose3d_parameters({"residual_threshold_m": 1000})["residual_threshold_m"]["value"] == 1000  # never drop
    assert FIXED["pose3d"]["keypoint_score"]["value"] == 0.3


@pytest.mark.parametrize("config, match", [
    ({"keypoint_score": 0.5}, "unknown keys"),
    ({"residual_threshold_m": 0}, "residual_threshold_m"),
    ({"residual_threshold_m": -0.1}, "residual_threshold_m"),
    ({"residual_threshold_m": float("nan")}, "residual_threshold_m"),
    ({"residual_threshold_m": float("inf")}, "residual_threshold_m"),
    ({"residual_threshold_m": True}, "residual_threshold_m"),
    ({"residual_threshold_m": "0.1"}, "residual_threshold_m"),
    ({"min_cameras": 1}, "min_cameras"),
    ({"min_cameras": 2.0}, "min_cameras"),
    ({"min_cameras": True}, "min_cameras"),
    ({"min_cameras": "3"}, "min_cameras"),
])
def test_pose3d_parameters_rejected(config, match):
    with pytest.raises(ValueError, match=match):
        pose3d_parameters(config)
