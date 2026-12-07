# sync.json format, schema_version 0.1

## Purpose

`sync.json` holds the time offset of each camera's video relative to a common timeline, keyed by camera ID. It is an input of the core: the stages that combine cameras apply the offsets (raw per-camera data stays in each camera's own frame numbers until then). In Go2Kin v2 it is written by the app's sync step (audio or light); the v1 adapter writes it from a Go2Kin v1 trial.

## Conventions

- **Time convention:** time in camera k's video = common time + `offsets_s[k]`. Common time 0 is the first frame of the reference camera, whose offset is exactly 0. The file states this in its `convention` field.
- So a camera with offset 0.03 s at 100 fps shows common frame s at its own frame s + 3: its first 3 frames come before common time 0.
- **Cameras** are keyed by camera ID (`^cam\d{2}$`), the same IDs as in `calibration.json`.
- **Units:** seconds. Offsets may be negative.
- UTF-8, indented by 2, written atomically (temporary file, then replace).

## Layout

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.sync",
  "convention": "time in camera k's video = common time + offsets_s[k]; common time 0 = reference camera's first frame",
  "status": "synced",
  "method": "light",
  "reference_camera": "cam02",
  "offsets_s": {"cam01": 0.02, "cam02": 0.0, "cam03": 0.03, "cam04": 0.04},
  "method_params": {"led_roi_px": {"cam01": [794, 823, 80, 80]}},
  "quality": null,
  "provenance": {"converted_from": "go2kin_v1", "source": "trial.json sync block",
                 "estimated_by": "go2kin v1 light_sync",
                 "source_offsets_frames": {"cam01": 2, "cam02": 0, "cam03": 3, "cam04": 4},
                 "source_fps": 100.0}
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"0.1"` |
| `kind` | string | `"go2kin.sync"` |
| `convention` | string | The time convention, in words (above) |
| `status` | string | `synced`, `failed` (sync attempted and failed) or `none` (not attempted) |
| `method` | string | `audio`, `light`, `v1_trimmed` (videos trimmed by v1 at sync time), `hardware`, `supplied` |
| `reference_camera` | string or null | Camera whose first frame is common time 0 |
| `offsets_s` | object or null | Camera ID → offset, seconds |
| `method_params` | object or null | Settings of the sync method (e.g. LED regions of interest, px) |
| `quality` | object or null | Quality figures of the sync |
| `provenance` | object or null | Where the offsets came from; a record only, no code reads it |

## Rules

The reader (`read_sync`) rejects a file that breaks any of these rules, with a `ValueError` naming the file and the field.

- Every field listed above is required; **unknown fields are rejected**.
- `kind` is `go2kin.sync`; `schema_version` is `0.1`. `convention` is a string; its text is not compared with the expected one.
- `status` and `method` take one of the values listed above.
- **`synced`:** `offsets_s` is an object with at least one camera; every key is a camera ID and every value a finite number; `reference_camera` is one of those cameras and its offset is exactly 0.0.
- **`failed` or `none`:** `offsets_s` and `reference_camera` are both null.
- `method_params`, `quality`, `provenance`: JSON objects or null; contents not validated.
- Not checked here (it needs other files): that the cameras match those of `calibration.json` and the videos.
- The writer (`write_sync`) validates before writing, so it never writes a file the reader would reject.

## Reading it

Python, with go2kin-core: the whole-frame shift of each camera, given each video's frame rate:

```python
from go2kin_core.formats.sync import read_sync
from go2kin_core.methods.time import offsets_in_frames

sync = read_sync("sync.json")
if sync.status == "synced":
    fps = {"cam01": 100.0, "cam02": 100.0, "cam03": 100.0, "cam04": 100.0}   # from each video
    shift = offsets_in_frames(sync.offsets_s, fps)    # {"cam01": 2, "cam02": 0, "cam03": 3, "cam04": 4}
    # common frame s = frame s + shift[k] of camera k
```

`offsets_in_frames` rounds `offsets_s[k] * fps[k]` to the nearest integer (Python `round`: halves go to the even integer).

MATLAB:

```matlab
s = jsondecode(fileread('sync.json'));
if strcmp(s.status, 'synced')
    shift_cam01 = round(s.offsets_s.cam01 * 100);   % frames, at 100 fps
end
```
