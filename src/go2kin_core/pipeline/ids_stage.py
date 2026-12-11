"""The ids stage: which detections are the same person, across cameras and frames -> ids.h5 + records/ids.json.

Parameters (defaults) and fixed values: DEFAULTS[STAGE] and FIXED[STAGE], in
pipeline/method_parameters.py.
"""

import math

from go2kin_core.pipeline.method_parameters import DEFAULTS

STAGE = "ids"
SPEC_VERSION = "0.1"
OUTPUT_FILE = "ids.h5"
RECORD_FILE = "records/ids.json"


def ids_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user".

    Every parameter is a finite number above 0 (not a boolean); unknown keys are refused.
    """
    config = {} if config is None else dict(config)
    defaults = DEFAULTS[STAGE]
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError(f"ids config: unknown keys {unknown} (allowed: {sorted(defaults)})")
    parameters = {name: {"value": config.get(name, default), "source": "user" if name in config else "default"}
                  for name, default in defaults.items()}
    for name, p in parameters.items():
        value = p["value"]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"ids config: {name} must be a finite number above 0, got {value!r}")
    return parameters
