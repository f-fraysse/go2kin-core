# Run record format (`records/<stage>.json`), schema_version 0.1

## Purpose

Every stage writes one run record next to its output, at `records/<stage>.json` in the run folder (`run_folder.md`). It says how the output was made: from which input files, with which parameter values, models and libraries, on which machine, and with what result. It is written when the stage completes and also when it fails.

The pipeline uses it to decide whether a stage can be skipped (the fingerprint and the output's SHA-256), and `seed_run` uses it to decide what to copy. A reader uses it to report and reproduce a result.

The record has two parts: an **envelope** common to every stage, and **stage-specific blocks** (`parameters`, `fixed`, `models`, `qa`, and the contents of `software` and `execution`) described per stage below.

## Conventions

- One JSON object, UTF-8, indented by 2, written atomically (temporary file, then replace). `kind` is `"go2kin.run_record"`, `schema_version` `"0.1"`.
- Timestamps are ISO 8601 with the UTC offset of the machine's local time, to the second (`2026-12-08T14:25:45+10:30`). Durations are in seconds.
- **File entries hold a file name only**, never a folder: `{"file": "pose2d.h5", "sha256": "…"}`. The run folder stays relocatable, and the SHA-256 identifies the file wherever it is.
- SHA-256 values are 64 lower-case hexadecimal characters.
- **`run_id` is the run that computed the stage**: the name of the run folder it was written in. A record copied by `seed_run` keeps it, so in a seeded run it differs from the folder's name.

## Layout

The envelope: every field is required and no other is allowed.

| Field | Type | Rule |
| --- | --- | --- |
| `schema_version` | string | `"0.1"` |
| `kind` | string | `"go2kin.run_record"` |
| `stage` | string, non-empty | the stage's name, e.g. `"pose2d"` |
| `spec_version` | string, non-empty | version of the stage's method specification |
| `run_id` | string, non-empty | name of the run folder the stage ran in |
| `status` | string | `"completed"` or `"failed"` |
| `started_at`, `finished_at` | string | ISO 8601 timestamps |
| `duration_s` | number ≥ 0 | seconds from start to finish |
| `inputs` | object | name → file entry, or name → group of file entries (one level, e.g. `inputs.videos.cam01`) |
| `outputs` | object | as `inputs`; `{}` when the stage failed |
| `parameters` | object | name → `{"value", "source"}`; `source` is `"default"` or `"user"` (set in `config.json`) |
| `fixed` | object | stage-specific: the method's fixed values, each with its source |
| `models` | object | stage-specific: the models used and their facts |
| `software` | object | stage-specific: versions of the software that ran |
| `execution` | object | stage-specific: how the run was executed (device, workers, …) |
| `fingerprint` | string or null | `"sha256:"` + 64 hex characters; `null` only when `status` is `"failed"` |
| `warnings` | list of strings | problems met during the run; for a failed run, the error |
| `qa` | object | stage-specific: quality figures of the output |

A file entry is `{"file": <file name>, "sha256": <hex>}`, both required.

## Rules

The reader (`read_run_record`) rejects a record that breaks any rule of the table above, with a `ValueError` naming the file and the field. The writer (`write_run_record`) checks the record the same way before writing, so it never writes a file the reader would reject. Beyond the table, the reader checks nothing: `fixed`, `models`, `software`, `execution` and `qa` are checked only as objects, and parameter values may be of any JSON type.

**The fingerprint** is the SHA-256 of a canonical JSON text (keys sorted, no whitespace, UTF-8, no NaN) of six things (`pipeline/fingerprint.py`):

- the SHA-256 of each input file (`inputs`);
- the parameter values, without their source, minus any parameter the stage leaves out;
- the fixed values (`fixed`), without their source;
- `spec_version`;
- the SHA-256 of each model file;
- the versions of the libraries that can change the result, as each stage lists them.

It leaves out everything that only describes how the run was executed or where things are: `execution` (device, GPU, driver, workers), the recorded-only entries of `software` (Python, NumPy, h5py, go2kin_core, the git commit), `run_id`, the timestamps and `warnings`. Parameters that only say where a model file is found (its URL) are left out too: the model file's hash stands for them. The `fixed` values enter by value, as the parameters do: changing a fixed value in the code changes the fingerprint even when `spec_version` stays the same. Their sources do not enter it. Two runs with the same fingerprint are expected to give the same output.

**A failed run** writes its record with status `"failed"`, `outputs` `{}`, the error in `warnings`, and no output file. Fields not filled before the failure are left empty (`{}`), or `null` for `fingerprint`.

**The skip rule** (`run_folder.md`) reads `status`, `fingerprint` and the `sha256` of the output's entry in `outputs`. A record that cannot be read counts as missing, and the stage runs again.

## Reading it

Python, with go2kin-core:

```python
from go2kin_core.formats.run_record import read_run_record

record = read_run_record(r"D:\data\P01\runs\pose2d_interval4\records\pose2d.json")
record.status                                     # "completed"
record.parameters["detection_interval"]           # {"value": 4, "source": "user"}
record.outputs["pose2d"]["sha256"]
```

`record` is a `RunRecord` dataclass with one attribute per field.

MATLAB:

```matlab
r = jsondecode(fileread('pose2d.json'));
r.parameters.detection_interval.value     % 4
r.qa.cam01.mean_keypoint_score
```

`jsondecode` does not apply the rules above; read the file with go2kin-core to have it checked.

## Stage-specific blocks

Each stage documents its blocks here when it is built.

### pose2d (detection and 2D pose)

Code: `pipeline/pose2d_stage.py`. Output: `pose2d.h5` (`pose2d.md`).

| Block | Content |
| --- | --- |
| `inputs` | `videos`: camera ID → `{file, sha256}` of each video (only cameras whose hash is known, in a failed record). pose2d reads no calibration or sync. |
| `outputs` | `pose2d`: `{file: "pose2d.h5", sha256}` |
| `parameters` | `detection_interval` (frames), `detector_model` and `pose_model` (model URLs). Defaults and reasons: `docs/parameters.md`. |
| `fixed` | `box_expansion`: `{value, source}` (`docs/parameters.md`) |
| `models` | `detector` and `pose`: `facts_file` (the facts file in `src/go2kin_core/models/`) followed by every field of that file: name, role, URL, file name, `sha256` of the ONNX file, input size, ONNX inputs and outputs, preprocessing, filtering (detector), decoding and keypoints (pose), each value with its source |
| `software` | `go2kin_core`, `git_commit`, `git_dirty` (tracked files changed; `null` outside a git checkout), `python`, `numpy`, `h5py`, `av`, `rtmlib`, `onnxruntime`, `opencv` (module versions), and `onnxruntime_distributions`, `opencv_distributions` (which installed packages provide those modules) |
| `execution` | `device` (`"cuda"`, `"cuda:<id>"` or `"cpu"`), `gpu` and `driver` (from nvidia-smi; `null` on CPU), `workers`, `start_method` (`"spawn"`), `providers`: camera ID → ONNX Runtime providers of the detector and the pose model |
| `qa` | camera ID → `frames`, `frames_with_detection`, `max_detections`, `propagated_boxes` (boxes with `bbox_source` = 0), `keypoints_nan_low_score` (keypoints with score ≤ 0, set to NaN in the file), `mean_keypoint_score` (over all detections; `null` if none), `throughput_fps` (frames per second of the frame loop) |

**Fingerprint:** the video hashes (camera ID → SHA-256), the parameter values except `detector_model` and `pose_model` (`FINGERPRINT_EXCLUDED_PARAMETERS`), the `fixed` values (`box_expansion`, without its source), `spec_version`, the SHA-256 of the two model files, and the versions of `rtmlib`, `onnxruntime`, `opencv` and `av` (`FINGERPRINT_LIBRARIES`). So pose2d's fingerprint does not depend on the calibration or the sync, and pose2d is skipped after a recalibration.

**A failed pose2d run:** if one or more cameras fail, `warnings` holds one line per failed camera (`"cam02: <error type>: <message>"`); any other failure gives one line (`"<error type>: <message>"`).

**Example:** the record of the regression run `pose2d_interval4` of trial `MTC_footy_mark_002` (8 Dec 2026, lab machine), written by the code of this version. The two `models` blocks are abridged (marked `…`): their full content is the facts files in `src/go2kin_core/models/`. `git_dirty` is `true` because the regression tool had uncommitted changes when it ran. Updated on 8 Dec 2026, when the fixed values entered the fingerprint: `fingerprint` is the value the current code gives for this run, recomputed from this record's own fields (the run wrote `sha256:a4719420e1611de07b8a87ce3f0c32aaab2d1930ccdf9cacbb8bd466d481b170`); every other field is as the run wrote it.

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.run_record",
  "stage": "pose2d",
  "spec_version": "0.1",
  "run_id": "pose2d_interval4",
  "status": "completed",
  "started_at": "2026-12-08T14:25:45+10:30",
  "finished_at": "2026-12-08T14:26:19+10:30",
  "duration_s": 34.133225,
  "inputs": {
    "videos": {
      "cam01": {
        "file": "MTC_footy_mark_002_cam01.mp4",
        "sha256": "d5614df9c2177e1943b1d1398bcc5187a19209a2f76955d20f22e297d9507186"
      },
      "cam04": {
        "file": "MTC_footy_mark_002_cam04.mp4",
        "sha256": "2e3836ee70325a62e8e550446d38851152262f557a0d4913e9e3895a45bf6622"
      }
    }
  },
  "outputs": {
    "pose2d": {
      "file": "pose2d.h5",
      "sha256": "3c65a4477e5a01d7b16d78da93aa223fa8afe8d601c67543795749aafedf1424"
    }
  },
  "parameters": {
    "detection_interval": {
      "value": 4,
      "source": "user"
    },
    "detector_model": {
      "value": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip",
      "source": "default"
    },
    "pose_model": {
      "value": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip",
      "source": "default"
    }
  },
  "fixed": {
    "box_expansion": {
      "value": 1.25,
      "source": "rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); inherited, unchecked"
    }
  },
  "models": {
    "detector": {
      "facts_file": "yolox_x_8xb8-300e_humanart-a39d44ed.json",
      "schema_version": "0.1",
      "kind": "go2kin.model_facts",
      "name": "YOLOX-x HumanArt",
      "role": "detector",
      "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip",
      "url_source": "rtmlib 0.0.16 tools/solution/body_with_feet.py:57 (BodyWithFeet 'performance' mode)",
      "file": "yolox_x_8xb8-300e_humanart-a39d44ed.onnx",
      "sha256": "8e9ea96a176bd48501eaaa77216e49ee30794d2f8ba80c7b9862beca4ea972da",
      "input_size": {
        "value": [640, 640],
        "source": "rtmlib 0.0.16 tools/solution/body_with_feet.py:58"
      },
      …
    },
    "pose": {
      "facts_file": "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.json",
      "schema_version": "0.1",
      "kind": "go2kin.model_facts",
      "name": "RTMPose-x HALPE_26",
      "role": "pose",
      "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip",
      "url_source": "rtmlib 0.0.16 tools/solution/body_with_feet.py:60 (BodyWithFeet 'performance' mode)",
      "file": "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.onnx",
      "sha256": "21bdaefd1a9b7934160987e754d8eca191bc44cccbfa3ba2ef71142c6dd05a9a",
      "input_size": {
        "value": [288, 384],
        "source": "rtmlib 0.0.16 tools/solution/body_with_feet.py:61 ([width, height])"
      },
      …
      "keypoint_set": "HALPE_26",
      …
    }
  },
  "software": {
    "go2kin_core": "0.1.0.dev0",
    "git_commit": "a694723fd2ddffba45b974291f2a8727520c8109",
    "git_dirty": true,
    "python": "3.11.18",
    "numpy": "2.4.6",
    "h5py": "3.16.0",
    "av": "18.1.1",
    "rtmlib": "0.0.16",
    "onnxruntime": "1.20.2",
    "opencv": "4.11.0",
    "onnxruntime_distributions": {
      "onnxruntime-gpu": "1.20.2"
    },
    "opencv_distributions": {
      "opencv-python": "4.10.0.84",
      "opencv-contrib-python": "4.11.0.86"
    }
  },
  "execution": {
    "device": "cuda",
    "gpu": "NVIDIA GeForce RTX 4060",
    "driver": "581.95",
    "workers": 2,
    "start_method": "spawn",
    "providers": {
      "cam01": {
        "detector": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "pose": ["CUDAExecutionProvider", "CPUExecutionProvider"]
      },
      "cam04": {
        "detector": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "pose": ["CUDAExecutionProvider", "CPUExecutionProvider"]
      }
    }
  },
  "fingerprint": "sha256:618ebc7699ef9f2d05cf534a448ea81f27f41d9164748903aad4674f75194bdd",
  "warnings": [],
  "qa": {
    "cam01": {
      "frames": 481,
      "frames_with_detection": 481,
      "max_detections": 2,
      "propagated_boxes": 720,
      "keypoints_nan_low_score": 0,
      "mean_keypoint_score": 0.7484621405601501,
      "throughput_fps": 16.34639396731961
    },
    "cam04": {
      "frames": 481,
      "frames_with_detection": 481,
      "max_detections": 2,
      "propagated_boxes": 378,
      "keypoints_nan_low_score": 0,
      "mean_keypoint_score": 0.8683671355247498,
      "throughput_fps": 19.655762541820536
    }
  }
}
```
