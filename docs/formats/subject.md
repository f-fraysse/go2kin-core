# subject.json format, schema_version 0.1

## Purpose

`subject.json` holds the anthropometrics of the person in a trial that the kinematics need: height and mass. Its schema is defined in go2kin-core (layer 2), but no pipeline stage reads it: the scaling step of this package, `ik_scale_model`, reads it to scale the OpenSim model (`ik_scale.md`). The v1 adapter writes it from the Go2Kin v1 subject file.

It deliberately holds no other personal information: no name, initials, age, sex or notes.

## Conventions

- **Units:** metres and kilograms.
- `subject_id` is an identifier (e.g. a study code), not a name.
- UTF-8, indented by 2, written atomically (temporary file, then replace).

## Layout

```json
{"schema_version": "0.1", "kind": "go2kin.subject", "subject_id": "P2510", "height_m": 1.78, "mass_kg": 72.4}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"0.1"` |
| `kind` | string | `"go2kin.subject"` |
| `subject_id` | string | Identifier of the subject |
| `height_m` | number or null | Standing height, metres |
| `mass_kg` | number or null | Body mass, kilograms |

## Rules

The reader (`read_subject`) rejects a file that breaks any of these rules, with a `ValueError` naming the file and the field.

- Every field listed above is required; **unknown fields are rejected**, so no other personal field can be stored.
- `kind` is `go2kin.subject`; `schema_version` is `0.1`.
- `subject_id` is a non-empty string.
- `height_m` and `mass_kg` are positive finite numbers, or null when unknown.
- The writer (`write_subject`) validates before writing, so it never writes a file the reader would reject.

## Reading it

Python, with go2kin-core:

```python
from go2kin_core.formats.subject import read_subject

subject = read_subject("subject.json")
print(subject.subject_id, subject.height_m, subject.mass_kg)   # mass_kg may be None
```

MATLAB:

```matlab
s = jsondecode(fileread('subject.json'));
height = s.height_m;     % [] if null
```
