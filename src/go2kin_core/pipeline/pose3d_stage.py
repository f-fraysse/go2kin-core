"""The pose3d stage: one 3D point per person, common frame and keypoint -> pose3d.h5 + records/pose3d.json.

Parameters (defaults) and fixed values: DEFAULTS[STAGE] and FIXED[STAGE], in
pipeline/method_parameters.py.
"""

import math

from go2kin_core.pipeline.method_parameters import DEFAULTS

STAGE = "pose3d"
SPEC_VERSION = "0.1"
OUTPUT_FILE = "pose3d.h5"
RECORD_FILE = "records/pose3d.json"


# ---------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------

def pose3d_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user".

    residual_threshold_m : a finite number above 0, not a boolean (metres)
    min_cameras          : an integer of at least 2, not a boolean (cameras)
    Unknown keys are refused.
    """
    config = {} if config is None else dict(config)
    defaults = DEFAULTS[STAGE]
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError(f"pose3d config: unknown keys {unknown} (allowed: {sorted(defaults)})")
    parameters = {name: {"value": config.get(name, default), "source": "user" if name in config else "default"}
                  for name, default in defaults.items()}
    threshold = parameters["residual_threshold_m"]["value"]
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or threshold <= 0):
        raise ValueError(f"pose3d config: residual_threshold_m must be a finite number above 0 (metres), "
                         f"got {threshold!r}")
    min_cameras = parameters["min_cameras"]["value"]
    if isinstance(min_cameras, bool) or not isinstance(min_cameras, int) or min_cameras < 2:
        raise ValueError(f"pose3d config: min_cameras must be an integer of at least 2, got {min_cameras!r}")
    return parameters
