# config.json format
 
## Purpose
 
`config.json` holds the user's overrides of the core methods' parameters, and nothing else. A parameter that is absent takes its default. A config with no overrides is a file containing `{}`.
 
Defaults and fixed values are defined in `pipeline/method_parameters.py`, each with its reason, and listed in `docs/parameters.md`.
 
The file is not the record of a run: each stage's run record holds the values it used, tagged `default` or `user` (`run_record.md`).
 
## Conventions
 
- **Sections are named by function**, like the stages in the code. The keys of a section are the parameters listed for that stage in `docs/parameters.md`, in the units given there. The sections are those of the five stages: `pose2d`, `ids`, `pose3d`, `pose3d_filt` and `ik`. The scaling step (`ik_scale_model`) has no section: it has no parameters.
- **No header:** no `kind`, no `schema_version`. Unknown sections and unknown parameters are rejected instead, because a misspelt parameter would otherwise be ignored, and the run would use the default without warning.
- **Execution settings are not here.** `device` and `workers` are call arguments: they describe the machine, not the method.
- UTF-8, indented by 2 and written atomically when go2kin-core writes it.
 
## Layout
 
One override (run the detector on every frame; the default is 4):
 
```json
{
  "pose2d": {
    "detection_interval": 1
  }
}
```
 
Weights of the `ik` stage (every IK keypoint at 1 but the wrists at 0.5, and the lumbar task at 1):

```json
{
  "ik": {
    "keypoint_weights": {
      "left_wrist": 0.5,
      "right_wrist": 0.5
    },
    "lumbar_extension_weight": 1.0
  }
}
```

No overrides:
 
```json
{}
```
 
The top level maps section names to sections. A section maps parameter names to values. A value is a string, a finite number, a boolean, a list of those, or an object whose values are finite numbers (one level: name → number, as the `ik` stage's `keypoint_weights`). An empty section is the same as an absent one.
 
## Rules
 
`read_config` rejects, with a `ValueError` naming the file and the key at fault:
 
- anything that does not follow the layout above, including a nested list as a value, or an object as a value whose values are not all finite numbers (a string, a boolean, a list or another object in it);
- `null`: to use a default, remove the key;
- a key repeated within one object, whether a section name or a parameter name (plain JSON parsers silently keep the last one);
- a zero-byte file or invalid JSON.
 
`write_config` applies the same checks before writing.
 
`validate_config` then checks the content: it rejects a section that no stage owns, passes each section to its stage's validator, and reports every error at once, before any stage runs.
 
## Reading it
 
Python, with go2kin-core: the parameters every stage would use, each with its source.
 
```python
from go2kin_core.pipeline.config import load_config, validate_config
 
parameters = validate_config(load_config(r"D:\data\P01\config.json"))   # absolute path
parameters["pose2d"]["detection_interval"]    # {"value": 1, "source": "user"}
parameters["pose2d"]["pose_model"]["source"]  # "default"
```
 
`load_config` also takes `None` (no overrides) or a dict with the same content as the file.
 
In MATLAB, `jsondecode(fileread('config.json'))` returns the overrides, without any of the checks above.