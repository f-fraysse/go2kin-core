# config.json format

## Purpose

`config.json` holds the user's overrides of the core's method parameters, and nothing else. A key that is absent takes its default. A config with no overrides is a file containing `{}`.

The defaults, the fixed values and the reason for each are defined in the code, in `pipeline/method_parameters.py`, and listed with their units in `docs/parameters.md`. This file does not repeat them.

The file is not the record of a run. Each stage writes the values it used in its run record, under `parameters`, each tagged `default` or `user`. The config file is not copied into the run folder.

## Conventions

- **Overrides only.** A key is present only to change its default. To go back to the default, remove the key.
- **Sections are named by function**, like the stages in the code. Today there is one section: `pose2d` (detection and 2D pose). The keys of each section are the parameters listed under that stage in `docs/parameters.md`.
- **No header:** no `kind`, no `schema_version`. Unknown sections and unknown keys are rejected instead. A misspelt key would otherwise be ignored without warning, and the run would quietly use the default.
- **Execution settings are not here.** `device` and `workers` are call arguments. They are settings of the machine, not of the method: the run record records them under `execution`, and they never appear in this file.
- Units are those of `docs/parameters.md` (metres, seconds, pixels, radians, frames).
- UTF-8, indented by 2 when written by go2kin-core, written atomically (temporary file, then replace).

## Layout

One override:

```json
{
  "pose2d": {
    "detection_interval": 4
  }
}
```

No overrides (every parameter takes its default):

```json
{}
```

| Level | Type | Meaning |
| --- | --- | --- |
| top level | object | Section name → section |
| section | object | Parameter name → value. May be empty (`{}`): same as absent |
| value | string, number, boolean, or list of those | The value that replaces the default |

## Rules

The reader (`read_config`) rejects a file that breaks any of these rules, with a `ValueError` that names the file and the section or key at fault.

- The top level is a JSON object, and each of its values is a JSON object (a section).
- Values are strings, finite numbers, booleans, or lists of those. Objects and nested lists are rejected.
- **`null` is rejected.** To use a key's default, remove the key.
- **A key repeated within one object is rejected**, whether it is a section name or a parameter name (plain JSON parsers keep the last one silently).
- A zero-byte file or invalid JSON is rejected; the message recalls that a config with no overrides contains `{}`.
- The writer (`write_config`) checks before writing, so it never writes a file the reader would reject.

These checks are structural. Which sections and keys exist, and which values each accepts, is checked in the pipeline by `validate_config`: it rejects a section that no stage owns (listing the allowed names), passes each section to its stage's validator, and reports every error in the file at once, before any stage runs.

## Reading it

Python, with go2kin-core: the parameters every stage would use, each with its source:

```python
from go2kin_core.pipeline.config import load_config, validate_config

parameters = validate_config(load_config(r"D:\data\P01\config.json"))   # absolute path
parameters["pose2d"]["detection_interval"]    # {"value": 4, "source": "user"}
parameters["pose2d"]["pose_model"]["source"]  # "default"
```

`load_config` also takes `None` (no overrides) or a dict with the same content as the file.

Structure only, without the pipeline:

```python
from go2kin_core.formats.config import read_config

overrides = read_config(r"D:\data\P01\config.json")   # {"pose2d": {"detection_interval": 4}}
```

MATLAB:

```matlab
c = jsondecode(fileread('config.json'));
if isfield(c, 'pose2d') && isfield(c.pose2d, 'detection_interval')
    interval = c.pose2d.detection_interval;   % user's override
end
```

`jsondecode` does not apply the rules above; read the file with go2kin-core to have it checked.
