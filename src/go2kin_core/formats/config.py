"""config.json: the user's overrides of the method parameters.

No header (no kind, no schema_version). The file holds overrides only: a key
that is absent takes its default. A config with no overrides is `{}`.

In memory: a plain dict, section name -> {parameter name -> value}.

This layer checks structure only; it does not know which sections or
parameters exist (the pipeline's validate_config does):

- the top level is a JSON object, and each of its values (a section) is a JSON object;
- parameter values are strings, finite numbers, booleans, or lists of those, or one level of object
  whose values are finite numbers (name -> number, e.g. the ik stage's keypoint_weights);
- null is rejected: a key is removed to use its default;
- a key repeated within one object is rejected (read_config).
"""

import functools
import json
import math

from go2kin_core.formats._json import DICT_SOURCE, check_object, fail, is_number, load_json, write_json_atomic

_NULL_MESSAGE = "null is not allowed: remove the key to use its default"
_EMPTY_CONFIG_HINT = "a config with no overrides contains {}"


def _check_scalar(value, source, field):
    """Require a string, a finite number or a boolean; return it."""
    if value is None:
        fail(source, field, _NULL_MESSAGE)
    if isinstance(value, (str, bool)):
        return value
    if is_number(value):
        if not math.isfinite(value):
            fail(source, field, f"expected a finite number, got {value!r}")
        return value
    fail(source, field, f"expected a string, number, boolean, list of those, or object of numbers, "
                        f"got {type(value).__name__}")


def _check_number(value, source, field):
    """Require a finite number, not a boolean; return it."""
    if value is None:
        fail(source, field, _NULL_MESSAGE)
    if isinstance(value, bool) or not is_number(value) or not math.isfinite(value):
        fail(source, field, f"expected a finite number, got {value!r}")
    return value


def _check_value(value, source, field):
    """Require a scalar (see _check_scalar), a list of scalars, or an object name -> finite number; return a copy."""
    if isinstance(value, list):
        return [_check_scalar(v, source, f"{field}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {_check_name(name, source, f"{field}.{name!r}"): _check_number(v, source, f"{field}.{name}")
                for name, v in value.items()}
    return _check_scalar(value, source, field)


def _check_name(name, source, field):
    if not isinstance(name, str):
        fail(source, field, f"keys must be strings, got {type(name).__name__}")
    return name


def config_from_dict(d, source=DICT_SOURCE):
    """Check the structure of a config dict and return a copy. Raises ValueError naming the section or key."""
    check_object(d, source, "<root>")
    config = {}
    for section, parameters in d.items():
        _check_name(section, source, repr(section))
        check_object(parameters, source, section)
        config[section] = {}
        for name, value in parameters.items():
            field = f"{section}.{_check_name(name, source, f'{section}.{name!r}')}"
            config[section][name] = _check_value(value, source, field)
    return config


def config_to_dict(config):
    """Return the JSON-ready dict of a config (a copy; sections and keys in their order)."""
    return {section: {name: list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value
                      for name, value in parameters.items()}
            for section, parameters in config.items()}


def _reject_repeated_keys(pairs, source):
    """object_pairs_hook: build the object, raising ValueError at the first repeated key."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            fail(source, key, "key repeated in the same object")
        obj[key] = value
    return obj


def read_config(path):
    """Read and check a config.json file.

    path    : path of the file
    returns : dict section name -> {parameter name -> value}
    """
    source = str(path)
    try:
        d = load_json(path, object_pairs_hook=functools.partial(_reject_repeated_keys, source=source))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: not valid JSON ({exc.msg}, line {exc.lineno} column {exc.colno}); "
                         f"{_EMPTY_CONFIG_HINT}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source}: not UTF-8 text; {_EMPTY_CONFIG_HINT}") from exc
    return config_from_dict(d, source=source)


def write_config(path, config):
    """Check and write a config to `path` atomically."""
    d = config_to_dict(config)
    config_from_dict(d, source=str(path))  # never write a file the reader would reject
    write_json_atomic(path, d)
