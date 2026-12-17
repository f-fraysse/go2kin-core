"""The user's config (config.json overrides) to the effective parameters of every stage.

load_config(config)     : None, a dict or a path -> the structurally checked dict
validate_config(config) : that dict -> section name -> {parameter name -> {value, source}}

SECTION_VALIDATORS links each config section to the stage validator that owns it.
Defaults and fixed values: pipeline/method_parameters.py.
"""

import os
from pathlib import Path

from go2kin_core.formats.config import config_from_dict, read_config
from go2kin_core.pipeline.ids_stage import ids_parameters
from go2kin_core.pipeline.ik_stage import ik_parameters
from go2kin_core.pipeline.pose2d_stage import pose2d_parameters
from go2kin_core.pipeline.pose3d_filt_stage import pose3d_filt_parameters
from go2kin_core.pipeline.pose3d_stage import pose3d_parameters

# Section name -> validator: dict of the user's values -> {name: {"value", "source"}}; raises ValueError.
SECTION_VALIDATORS = {
    "pose2d": pose2d_parameters,
    "ids": ids_parameters,
    "pose3d": pose3d_parameters,
    "pose3d_filt": pose3d_filt_parameters,
    "ik": ik_parameters,
}


def load_config(config):
    """The user's config as a checked dict.

    config  : None (no overrides), a dict, or the absolute path of a config.json
    returns : dict section name -> {parameter name -> value}; {} for None
    """
    if config is None:
        return {}
    if isinstance(config, dict):
        return config_from_dict(config)
    if isinstance(config, (str, os.PathLike)):
        path = Path(config)
        if not path.is_absolute():
            raise ValueError(f"config: path must be absolute, got {path}")
        return read_config(path)
    raise TypeError(f"config: expected None, a dict or a path, got {type(config).__name__}")


def validate_config(config):
    """Effective parameters of every stage, from the dict load_config returns.

    Every section is validated before this returns, so all errors in the config are
    found before any stage runs; they are reported together in one ValueError.

    config  : dict section name -> {parameter name -> value}; an absent section means all defaults
    returns : dict section name -> {parameter name -> {"value", "source"}}, one entry per stage
              in SECTION_VALIDATORS; source "user" for keys in config, "default" for the rest
    """
    errors = []
    unknown = sorted(set(config) - set(SECTION_VALIDATORS))
    if unknown:
        errors.append(f"unknown sections {unknown} (allowed: {sorted(SECTION_VALIDATORS)})")
    parameters = {}
    for section, validator in SECTION_VALIDATORS.items():
        try:
            parameters[section] = validator(config.get(section, {}))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError(f"config: {len(errors)} error(s):\n" + "\n".join(f"- {e}" for e in errors))
    return parameters
