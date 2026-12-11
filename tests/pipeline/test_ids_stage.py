import pytest

from go2kin_core.pipeline.ids_stage import ids_parameters
from go2kin_core.pipeline.method_parameters import DEFAULTS


# --- config -------------------------------------------------------------------------------------

def test_ids_parameters_defaults_and_user_values():
    p = ids_parameters({"track_memory_s": 2})
    assert p["track_memory_s"] == {"value": 2, "source": "user"}
    assert p["pair_threshold_rad"] == {"value": DEFAULTS["ids"]["pair_threshold_rad"], "source": "default"}
    assert set(p) == set(DEFAULTS["ids"])
    assert ids_parameters(None) == ids_parameters({})


@pytest.mark.parametrize("config, match", [
    ({"tracking": 1.0}, "unknown keys"),
    ({"pair_threshold_rad": 0}, "pair_threshold_rad"),
    ({"track_distance_m": -0.5}, "track_distance_m"),
    ({"min_time_seen_s": float("nan")}, "min_time_seen_s"),
    ({"track_memory_s": float("inf")}, "track_memory_s"),
    ({"duplicate_threshold": True}, "duplicate_threshold"),
    ({"duplicate_threshold": "0.1"}, "duplicate_threshold"),
])
def test_ids_parameters_rejected(config, match):
    with pytest.raises(ValueError, match=match):
        ids_parameters(config)
