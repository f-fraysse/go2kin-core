# calibration.json format, schema_version 0.1

## Purpose

`calibration.json` holds the intrinsics and extrinsics of every camera of a trial, keyed by camera ID. It is an input of the core: the stages that use camera geometry (undistortion, triangulation) read it. In Go2Kin v2 it is written by the calibration step of the app (Caliscope); the v1 adapter writes it from a Go2Kin v1 calibration.

The adapter also writes `calibration_pinhole.json`: the same file with distortion dropped (model `pinhole`), K, R and t unchanged. It reproduces v1/Pose2Sim triangulation, which ignored distortion, and is used only for the regression comparison.

## Conventions

- **Cameras** are keyed by camera ID: `cam01`, `cam02`, … (pattern `^cam\d{2}$`). Serial numbers are metadata only.
- **OpenCV camera model:** x_cam = R(rotation) @ X_world + translation. `rotation` is a Rodrigues (rotation) vector, world to camera, in radians; `translation` is in metres; `size` is [width, height] in pixels. The file states this in its `convention` field.
- **Intrinsic matrix** K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]], pixels.
- **Distortion** in OpenCV order: (k1, k2, p1, p2, k3) for `brown_conrady`, (k1, k2, k3, k4) for `kannala_brandt`.
- Camera parameter names follow Caliscope (`size`, `matrix`, `distortions`, `rotation`, `translation`); the other names are ours.
- Numbers are stored as JSON numbers and read as float64. UTF-8, indented by 2, written atomically (temporary file, then replace).

## Layout

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.calibration",
  "convention": "OpenCV: x_cam = R(rotation) @ X_world + translation; rotation is a Rodrigues vector (rad); translation in metres; size = [width, height] px",
  "created_by": "go2kin_core.adapters.v1 0.1.0.dev0",
  "created_at": "2026-12-02T15:53:28+10:30",
  "cameras": {
    "cam01": {
      "size": [1920, 1080],
      "model": "brown_conrady",
      "matrix": [[1194.773, 0.0, 968.417], [0.0, 1193.996, 512.944], [0.0, 0.0, 1.0]],
      "distortions": [0.05382, -0.20208, -0.00607, 0.00118, 0.22632],
      "estimated_coefficients": ["k1", "k2", "p1", "p2", "k3"],
      "rotation": [0.9551, 1.4916, -1.5823],
      "translation": [-0.8321, 1.0227, 2.4944],
      "quality": {"intrinsic_rms_px": 0.254, "intrinsic_frames": 30},
      "metadata": {"serial": "C3501326042700", "lens_mode": "linear", "zoom": null, "intrinsics_source": null}
    }
  },
  "extrinsics_quality": {"bundle_rms_px": null, "n_points": null},
  "board": {"type": "charuco", "columns": 5, "rows": 7, "square_size_m": 0.119,
            "marker_ratio": 0.75, "dictionary": "DICT_4X4_50"},
  "provenance": {"converted_from": "go2kin_v1", "source_file": "calibrations/calibration_2026-11-02-15-35.json",
                 "source_sha256": "…", "v1_charuco": {}, "dropped_cameras": []}
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"0.1"` |
| `kind` | string | `"go2kin.calibration"` |
| `convention` | string | The camera convention, in words (above) |
| `created_by` | string | Program and version that wrote the file |
| `created_at` | string | Time of writing (ISO 8601 with offset, by convention) |
| `cameras` | object | Camera ID → camera (below); at least one |
| `extrinsics_quality` | object | Quality of the extrinsic fit (e.g. bundle RMS, px); values may be null |
| `board` | object | Calibration board description |
| `provenance` | object | Where the calibration came from |

Per camera:

| Field | Type | Meaning |
| --- | --- | --- |
| `size` | [int, int] | Image width, height, pixels |
| `model` | string | `brown_conrady`, `pinhole` or `kannala_brandt` |
| `matrix` | 3 × 3 numbers | Intrinsic matrix K, pixels |
| `distortions` | list of numbers | 5 values (`brown_conrady`, `pinhole`) or 4 (`kannala_brandt`), OpenCV order |
| `estimated_coefficients` | list of strings | Names of the distortion coefficients that were fitted |
| `rotation` | 3 numbers | Rodrigues vector, world → camera, rad |
| `translation` | 3 numbers | World → camera, metres |
| `quality` | object | Quality of the intrinsic fit (e.g. `intrinsic_rms_px`, `intrinsic_frames`) |
| `metadata` | object | Camera metadata (e.g. `serial`, `lens_mode`, `zoom`, `intrinsics_source`) |

## Rules

The reader (`read_calibration`) rejects a file that breaks any of these rules, with a `ValueError` naming the file and the field.

- Every field listed above is required, at the top level and in each camera. **Unknown fields are rejected** at both levels.
- `kind` is `go2kin.calibration`; `schema_version` is `0.1`.
- `convention`, `created_by`, `created_at` are strings. Their content is not checked (`created_at` is not parsed; `convention` is not compared with the expected text).
- Camera IDs match `^cam\d{2}$`; there is at least one camera.
- `size`: two positive integers.
- `matrix`: 3 × 3 finite numbers; last row exactly [0, 0, 1]; fx > 0 and fy > 0. Skew, cx and cy are not checked.
- `model` is one of the three models. Number of `distortions`: 5 for `brown_conrady` and `pinhole`, 4 for `kannala_brandt`; all finite.
- `estimated_coefficients`: strings, no duplicates, each a coefficient of the model: (k1, k2, p1, p2, k3) for `brown_conrady`, (k1, k2, k3, k4) for `kannala_brandt`, none for `pinhole`. `pinhole` also requires all five distortions to be 0.
- `rotation`, `translation`: 3 finite numbers each.
- `quality`, `metadata`, `extrinsics_quality`, `board`, `provenance`: JSON objects; their contents are not validated (values may be null).
- The writer (`write_calibration`) validates before writing, so it never writes a file the reader would reject.

## Reading it

Python, with go2kin-core:

```python
from go2kin_core.formats.calibration import read_calibration, rotation_matrix

cal = read_calibration("calibration.json")
cam = cal.cameras["cam01"]
K = cam.matrix                  # (3, 3) float64, pixels
dist = cam.distortions          # (5,) float64, k1 k2 p1 p2 k3
R = rotation_matrix(cam)        # (3, 3), world -> camera
t = cam.translation             # (3,), metres
# project a world point X (metres): x_cam = R @ X + t, then K and distortion as in OpenCV
```

Python, plain JSON (no go2kin-core), with OpenCV:

```python
import json, cv2, numpy as np

with open("calibration.json", encoding="utf-8") as f:
    cam = json.load(f)["cameras"]["cam01"]
rvec = np.array(cam["rotation"])
R, _ = cv2.Rodrigues(rvec)
K = np.array(cam["matrix"]); dist = np.array(cam["distortions"]); t = np.array(cam["translation"])
```

MATLAB:

```matlab
cal = jsondecode(fileread('calibration.json'));
cam = cal.cameras.cam01;
K = cam.matrix;                          % 3 x 3
r = cam.rotation;                        % Rodrigues vector, rad
theta = norm(r); k = r / theta;          % Rodrigues formula (assumes theta > 0)
S = [0 -k(3) k(2); k(3) 0 -k(1); -k(2) k(1) 0];
R = eye(3) + sin(theta) * S + (1 - cos(theta)) * S * S;   % world -> camera: x_cam = R * X + t
t = cam.translation;                     % metres
```
