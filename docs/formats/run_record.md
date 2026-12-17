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
 
record = read_run_record(r"D:\data\P01\runs\pose2d_interval1\records\pose2d.json")
record.status                                     # "completed"
record.parameters["detection_interval"]           # {"value": 1, "source": "user"}
record.outputs["pose2d"]["sha256"]
```
 
`record` is a `RunRecord` dataclass with one attribute per field.
 
MATLAB:
 
```matlab
r = jsondecode(fileread('pose2d.json'));
r.parameters.detection_interval.value     % 1
r.qa.cam01.mean_keypoint_score
```
 
`jsondecode` does not apply the rules above; read the file with go2kin-core to have it checked.
 
## Stage-specific blocks
 
Each stage documents its blocks here when it is built.
 
### pose2d (detection and 2D pose)
 
Code: `pipeline/pose2d_stage.py`. Output: `pose2d.h5` (`pose2d.md`).
 
| Block | Content |
| --- | --- |
| `inputs` | `videos`: camera ID → `{file, sha256}` of each video. A failed record lists only the cameras whose hash was known when the run failed. pose2d reads no calibration or sync. |
| `outputs` | `pose2d`: `{file: "pose2d.h5", sha256}` |
| `parameters` | `detection_interval` (frames), `detector_model` and `pose_model` (model URLs). Defaults and reasons: `docs/parameters.md`. |
| `fixed` | `box_expansion` and `box_keypoint_score`: `{value, source}` each (`docs/parameters.md`) |
| `models` | `detector` and `pose`: `facts_file` (the facts file in `src/go2kin_core/models/`) followed by every field of that file: name, role, URL, file name, `sha256` of the ONNX file, input size, ONNX inputs and outputs, preprocessing, filtering (detector), decoding and keypoints (pose), each value with its source |
| `software` | `go2kin_core`, `git_commit`, `git_dirty` (tracked files changed; `null` outside a git checkout), `python`, `numpy`, `h5py`, `av`, `rtmlib`, `onnxruntime`, `opencv` (module versions), and `onnxruntime_distributions`, `opencv_distributions` (which installed packages provide those modules) |
| `execution` | `device` (`"cuda"`, `"cuda:<id>"` or `"cpu"`), `gpu` and `driver` (from nvidia-smi; `null` on CPU), `workers`, `start_method` (`"spawn"`), `providers`: camera ID → ONNX Runtime providers of the detector and the pose model |
| `qa` | camera ID → `frames`, `frames_with_detection`, `max_detections`, `propagated_boxes` (boxes with `bbox_source` = 0), `poses_without_box` (poses given no box between detector frames, and so no pose on that frame: `pose2d.md`, Detection interval; computed from `n_detections` and `detection_interval`; 0 at interval 1; since `spec_version` 0.2), `keypoints_nan_low_score` (keypoints with score ≤ 0, set to NaN in the file), `mean_keypoint_score` (over all detections; `null` if none), `throughput_fps` (frames per second of the frame loop) |
 
**Fingerprint:** the video hashes (camera ID → SHA-256), the parameter values except `detector_model` and `pose_model` (`FINGERPRINT_EXCLUDED_PARAMETERS`), the `fixed` values (`box_expansion` and `box_keypoint_score`, without their sources), `spec_version`, the SHA-256 of the two model files, and the versions of `rtmlib`, `onnxruntime`, `opencv` and `av` (`FINGERPRINT_LIBRARIES`). So pose2d's fingerprint does not depend on the calibration or the sync, and pose2d is skipped after a recalibration.
 
**A failed pose2d run:** if one or more cameras fail, `warnings` holds one line per failed camera (`"cam02: <error type>: <message>"`); any other failure gives one line (`"<error type>: <message>"`).
 
**Example:** the record of the regression run `pose2d_interval1_home` of trial `walk_multiperson_001` (14 Dec 2026, home machine, `spec_version` 0.2, detection interval 1). The two `models` blocks are abridged (marked `…`): their full content is the facts files in `src/go2kin_core/models/`. The `ids` example below comes from the run `pose2d_interval1` (lab `pose2d.h5`, 8 Dec 2026); the `pose3d` and `pose3d_filt` examples from the run `pose2d_interval4_boxfix` (17 Dec 2026); the `ik` example from the same run of `P01_test_new_sync` (17 Dec 2026).

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.run_record",
  "stage": "pose2d",
  "spec_version": "0.2",
  "run_id": "pose2d_interval1_home",
  "status": "completed",
  "started_at": "2026-12-14T21:20:24+10:30",
  "finished_at": "2026-12-14T21:23:36+10:30",
  "duration_s": 192.550665,
  "inputs": {
    "videos": {
      "cam01": {
        "file": "walk_multiperson_001_cam01.mp4",
        "sha256": "85b97475bc6d316d3e1fb91ff5f3d36d9cdbedf8a431950f14f561a7d2eef9b8"
      },
      "cam02": {
        "file": "walk_multiperson_001_cam02.mp4",
        "sha256": "c7974a4747105fefbd866e0ebfbc399c8376ee1bbd19b4c9c5296ce9b0b2635f"
      },
      "cam03": {
        "file": "walk_multiperson_001_cam03.mp4",
        "sha256": "ddbb46994cae0cf5bad423516facd5f3aa7b7db9ccae97b77aee4c86f2e32fcb"
      },
      "cam04": {
        "file": "walk_multiperson_001_cam04.mp4",
        "sha256": "99e890160c5e36ae873add177c0ca0b2c67a4ce6d8ad580b526b2b48216667fd"
      }
    }
  },
  "outputs": {
    "pose2d": {
      "file": "pose2d.h5",
      "sha256": "f0321cdd37640b497aa6379e9d560c72140dd763bef7f86fc5394b707ff8e9bc"
    }
  },
  "parameters": {
    "detection_interval": {
      "value": 1,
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
      "source": "the value of rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); inherited, unchecked; used in our rule for boxes rebuilt between detector frames (session 6b)"
    },
    "box_keypoint_score": {
      "value": 0.3,
      "source": "ours, empirical: the value pose3d uses as its keypoint gate (FIXED[\"pose3d\"][\"keypoint_score\"]), set separately so that the two stages stay independent; session 6b, P01_test_new_sync cam01 (the subject cut by the image edge), detection interval 4: 41 of the subject's detections more than 100 px from interval 1's with the previous rule (all keypoints, not clipped), 5 with this one"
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
    "git_commit": "e80bafe3661ce94968c8618acfe02d250477c79f",
    "git_dirty": false,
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
    "gpu": "NVIDIA GeForce RTX 5070",
    "driver": "610.88",
    "workers": 4,
    "start_method": "spawn",
    "providers": {
      "cam01": {
        "detector": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "pose": ["CUDAExecutionProvider", "CPUExecutionProvider"]
      },
      "cam02": {
        "detector": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "pose": ["CUDAExecutionProvider", "CPUExecutionProvider"]
      },
      "cam03": {
        "detector": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "pose": ["CUDAExecutionProvider", "CPUExecutionProvider"]
      },
      "cam04": {
        "detector": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "pose": ["CUDAExecutionProvider", "CPUExecutionProvider"]
      }
    }
  },
  "fingerprint": "sha256:b0751326b2c150297a9dccc31004dcf203bd091e310776345910f9360a087d7c",
  "warnings": [],
  "qa": {
    "cam01": {
      "frames": 897,
      "frames_with_detection": 897,
      "max_detections": 2,
      "propagated_boxes": 0,
      "poses_without_box": 0,
      "keypoints_nan_low_score": 0,
      "mean_keypoint_score": 0.8639864325523376,
      "throughput_fps": 4.7947287541075685
    },
    "cam02": {
      "frames": 897,
      "frames_with_detection": 897,
      "max_detections": 3,
      "propagated_boxes": 0,
      "poses_without_box": 0,
      "keypoints_nan_low_score": 0,
      "mean_keypoint_score": 0.851908802986145,
      "throughput_fps": 4.762706981074007
    },
    "cam03": {
      "frames": 897,
      "frames_with_detection": 897,
      "max_detections": 3,
      "propagated_boxes": 0,
      "poses_without_box": 0,
      "keypoints_nan_low_score": 0,
      "mean_keypoint_score": 0.8320695757865906,
      "throughput_fps": 4.736827126013457
    },
    "cam04": {
      "frames": 897,
      "frames_with_detection": 897,
      "max_detections": 2,
      "propagated_boxes": 0,
      "poses_without_box": 0,
      "keypoints_nan_low_score": 0,
      "mean_keypoint_score": 0.8654662370681763,
      "throughput_fps": 4.797525095756164
    }
  }
}
```

### ids (association and tracking)

Code: `pipeline/ids_stage.py`. Output: `ids.h5` (`ids.md`).

| Block | Content |
| --- | --- |
| `inputs` | `pose2d`: `{file: "pose2d.h5", sha256}`; `calibration` and `sync`: `{file, sha256}` of the run's frozen `inputs/calibration.json` and `inputs/sync.json`. A failed record lists only the files hashed before the failure. |
| `outputs` | `ids`: `{file: "ids.h5", sha256}` |
| `parameters` | `duplicate_threshold` (unitless), `pair_threshold_rad` (radians), `track_distance_m` (metres), `track_memory_s` and `min_time_seen_s` (seconds). Defaults and reasons: `docs/parameters.md`. |
| `fixed` | `duplicate_keypoint_score`, `joint_score`, `min_shared_joints`, `min_cameras` (`FIXED["ids"]`); `association_keypoints`, the pose model's list, with source `model facts <facts file>: <its source>`; `undistort_max_iterations`, `undistort_tolerance_px`, `round_trip_tolerance_px` (the constants of `methods/camera.py`). Each `{value, source}` (`docs/parameters.md`). |
| `models` | `{}`. The pose model is identified by its SHA-256 in `records/pose2d.json`, which the stage reads to find the association keypoints; it is covered by the hash of `pose2d.h5`. |
| `software` | `go2kin_core`, `git_commit`, `git_dirty`, `python`, `numpy`, `h5py`, `scipy`, `opencv` (module versions) |
| `execution` | `{}`: the stage runs on the CPU, in the calling process; `device` and `workers` are not used. |
| `qa` | see below |

`qa`, every count over the frames of the common timeline (`ids.md`, Conventions):

| Field | Meaning |
| --- | --- |
| `n_frames`, `fps` | F, the length of the common timeline, and its frame rate (Hz) |
| `duplicates_marked` | camera ID → detections marked in `duplicate_of` |
| `frames_by_person_count` | `"0"`, `"1"`, `"2"`, `"3_or_more"` → number of frames with that many persons, after short tracks are removed |
| `tracks` | one entry per person of the file, in its order: `first_frame`, `last_frame`, `frames_seen` |
| `mean_cameras_per_person` | mean number of cameras seeing a person, over the frames and persons seen; `null` if none |
| `unassigned_detections` | camera ID → detections neither marked as duplicates nor in a person, after short tracks are removed |
| `pair_cost_rad` | `median` and `p95` of `pair_cost` over the frames and persons seen (radians); `null` if none |
| `pair_cost_px` | the same times `focal_length_px`, the median focal length of the trial's cameras: the pixels these angles span at the image centre; away from the centre the same angle spans more pixels. For readers only; nothing is computed from it |
| `pair_threshold_px` | `pair_threshold_rad` × `focal_length_px`, pixels at the image centre; for readers only |
| `joints_behind_camera` | joints left out of a pair's cost because they triangulate at or behind a camera, counted in the pairs chosen by the assignment: `associate_frame`'s `n_joints_behind`, summed over the frames |
| `same_camera_conflicts` | groups holding two detections of one camera, counted once per camera and group, summed over the frames |
| `largest_matched_distance_m` | largest distance at which a person was matched to its track (metres); `null` if none |
| `longest_gap_bridged_frames` | longest run of frames in which a track was not seen and then continued |
| `short_tracks_removed` | `tracks` removed for being seen less than `min_time_seen_s`, and the `frames` they were seen in |
| `points_not_undistorted` | keypoints that `undistort_points` returned as NaN (the round trip failed); they take no part |

**Fingerprint:** the SHA-256 of `pose2d.h5`, of the calibration and of the sync; the parameter values; the `fixed` values (without their sources, so the association keypoints and the undistortion constants are in); `spec_version`; no model hashes; and the versions of `scipy` (assignments and groups) and `opencv` (undistortion) (`FINGERPRINT_LIBRARIES`). A recalibration therefore reruns ids but not pose2d.

**Warnings:** one line when `same_camera_conflicts` is above 0, one when `points_not_undistorted` is above 0. A failed run adds the error (`"<error type>: <message>"`).

**Example:** the record of the regression run `pose2d_interval1` of trial `walk_multiperson_001` (14 Dec 2026, home machine, spec_version 0.4), complete.

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.run_record",
  "stage": "ids",
  "spec_version": "0.4",
  "run_id": "pose2d_interval1",
  "status": "completed",
  "started_at": "2026-12-14T18:08:35+10:30",
  "finished_at": "2026-12-14T18:08:38+10:30",
  "duration_s": 3.186512,
  "inputs": {
    "pose2d": {
      "file": "pose2d.h5",
      "sha256": "8644377de822e104a8f5e7a14fb3ebeff03efe0f1851d33a802fff3b9bb40441"
    },
    "calibration": {
      "file": "calibration.json",
      "sha256": "0e3609cd4ef7a4cb7f75d4b4d9e5f405af874c9b7d4eb9541203203553547cf0"
    },
    "sync": {
      "file": "sync.json",
      "sha256": "5107ad37d71f8d3b5ecd5d75e0fc26b697fad2f9310b063abc733d236923b0cb"
    }
  },
  "outputs": {
    "ids": {
      "file": "ids.h5",
      "sha256": "11b3c629efe81b2c037d14e84a1ad88894349caf6f024c6d5d037858c4978811"
    }
  },
  "parameters": {
    "duplicate_threshold": {
      "value": 0.1,
      "source": "default"
    },
    "pair_threshold_rad": {
      "value": 0.0076,
      "source": "default"
    },
    "track_distance_m": {
      "value": 0.5,
      "source": "default"
    },
    "track_memory_s": {
      "value": 1.0,
      "source": "default"
    },
    "min_time_seen_s": {
      "value": 0.1,
      "source": "default"
    }
  },
  "fixed": {
    "duplicate_keypoint_score": {
      "value": 0.5,
      "source": "ours, empirical: session 4b, keypoints above 0.5 separate true duplicates from pairs of real people; with 0.1 they overlap"
    },
    "joint_score": {
      "value": 0.1,
      "source": "ours: used in every test of sessions 4a to 4c, not varied; first taken from RapidPoseTriangulation's visibility threshold"
    },
    "min_shared_joints": {
      "value": 3,
      "source": "ours: used in every test of sessions 4a to 4c, not varied"
    },
    "min_cameras": {
      "value": 2,
      "source": "the smallest number of views from which a 3D position can be computed"
    },
    "association_keypoints": {
      "value": [
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle"
      ],
      "source": "model facts rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.json: ours: the 12 limb joints used in the association and tracking tests of sessions 4a to 4c (10 Dec 2026)"
    },
    "undistort_max_iterations": {
      "value": 100,
      "source": "methods/camera.py UNDISTORT_MAX_ITERATIONS (session 4a; docs/parameters.md)"
    },
    "undistort_tolerance_px": {
      "value": 1e-12,
      "source": "methods/camera.py UNDISTORT_TOLERANCE_PX (session 4a; docs/parameters.md)"
    },
    "round_trip_tolerance_px": {
      "value": 0.01,
      "source": "methods/camera.py ROUND_TRIP_TOLERANCE_PX (session 4a; docs/parameters.md)"
    }
  },
  "models": {},
  "software": {
    "go2kin_core": "0.1.0.dev0",
    "git_commit": "b724f796951a4f2fe8f4fee7b3d1c5bc9c3934c3",
    "git_dirty": false,
    "python": "3.11.18",
    "numpy": "2.4.6",
    "h5py": "3.16.0",
    "scipy": "1.17.1",
    "opencv": "4.11.0"
  },
  "execution": {},
  "fingerprint": "sha256:09c9d579b3981c9cc59ac79b7d7ec98b54432d0252d053945c15cf13a613a963",
  "warnings": [
    "1 keypoint(s) could not be undistorted (the round trip failed) and were left out"
  ],
  "qa": {
    "n_frames": 897,
    "fps": 50.0,
    "duplicates_marked": {
      "cam01": 0,
      "cam02": 3,
      "cam03": 17,
      "cam04": 0
    },
    "frames_by_person_count": {
      "0": 0,
      "1": 95,
      "2": 802,
      "3_or_more": 0
    },
    "tracks": [
      {
        "first_frame": 0,
        "last_frame": 896,
        "frames_seen": 897
      },
      {
        "first_frame": 91,
        "last_frame": 896,
        "frames_seen": 802
      }
    ],
    "mean_cameras_per_person": 3.4379046497939965,
    "unassigned_detections": {
      "cam01": 5,
      "cam02": 0,
      "cam03": 81,
      "cam04": 2
    },
    "pair_cost_rad": {
      "median": 0.001665705000050366,
      "p95": 0.0026587296510115262
    },
    "pair_cost_px": {
      "median": 3.295161049890681,
      "p95": 5.2596002220907785,
      "focal_length_px": 1978.2380732428883
    },
    "pair_threshold_px": 15.034609356645952,
    "joints_behind_camera": 81,
    "same_camera_conflicts": 0,
    "largest_matched_distance_m": 0.25021660157120523,
    "longest_gap_bridged_frames": 2,
    "short_tracks_removed": {
      "tracks": 0,
      "frames": 0
    },
    "points_not_undistorted": 1
  }
}
```

### pose3d (triangulation)

Code: `pipeline/pose3d_stage.py`. Output: `pose3d.h5` (`pose3d.md`).

| Block | Content |
| --- | --- |
| `inputs` | `pose2d`: `{file: "pose2d.h5", sha256}`; `ids`: `{file: "ids.h5", sha256}`; `calibration`: `{file, sha256}` of the run's frozen `inputs/calibration.json`. A failed record lists only the files hashed before the failure. pose3d reads no sync: the common timeline is the one in `ids.h5`. |
| `outputs` | `pose3d`: `{file: "pose3d.h5", sha256}` |
| `parameters` | `residual_threshold_m` (metres), `min_cameras_to_solve` (cameras; named `min_cameras` before 17 Dec 2026, so older records give that name). Defaults and reasons: `docs/parameters.md`. |
| `fixed` | `keypoint_score` (`FIXED["pose3d"]`); `undistort_max_iterations`, `undistort_tolerance_px`, `round_trip_tolerance_px` (the constants of `methods/camera.py`). Each `{value, source}` (`docs/parameters.md`). |
| `models` | `{}`. The pose model is covered by the hash of `pose2d.h5`. |
| `software` | `go2kin_core`, `git_commit`, `git_dirty`, `python`, `numpy`, `h5py`, `opencv` (module versions) |
| `execution` | `{}`: the stage runs on the CPU, in the calling process; `device` and `workers` are not used. |
| `qa` | see below |

`qa`, every count over the points (frame, person, keypoint) of the file (`pose3d.md`):

| Field | Meaning |
| --- | --- |
| `n_frames`, `fps`, `n_persons`, `n_keypoints` | F, P and K of the file, and the common frame rate (Hz) |
| `points` | `person_seen`: points where the person is seen in `ids.h5` (any camera); `solved`; `missing_fewer_than_2_available`: points of a person seen with fewer than 2 cameras available; `missing_no_set_passed`: points with 2 or more cameras available and no set of cameras that passed. The last three add up to `person_seen`. |
| `solved_by_cameras_used` | `"2"` to `"<C>"` → solved points by number of cameras used |
| `solved_from_fewer_than_available` | solved points with at least one available camera left out |
| `cameras_left_out` | camera ID → solved points where that camera was available and not used (state 1) |
| `residual_m` | `median` and `p95` of `residual` over the cameras used (state 2), metres; `null` if none |
| `residual_left_out_m` | the same over the cameras left out of solved points (state 1), metres; `null` if none |
| `points_not_undistorted` | keypoints of the persons' detections that `undistort_points` returned as NaN (the round trip failed); they are not used |

**Fingerprint:** the SHA-256 of `pose2d.h5`, of `ids.h5` and of the calibration; the parameter values; the `fixed` values (without their sources, so the undistortion constants are in); `spec_version`; no model hashes; and the version of `opencv` (undistortion) (`FINGERPRINT_LIBRARIES`). A recalibration therefore reruns ids and pose3d but not pose2d.

**Warnings:** one line when `points_not_undistorted` is above 0. A failed run adds the error (`"<error type>: <message>"`).

**Example:** the record of the regression run `pose2d_interval4_boxfix` of trial `walk_multiperson_001` (17 Dec 2026, home machine, session 7c, after the rename of `min_cameras` to `min_cameras_to_solve`), complete.

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.run_record",
  "stage": "pose3d",
  "spec_version": "0.1",
  "run_id": "pose2d_interval4_boxfix",
  "status": "completed",
  "started_at": "2026-12-17T10:19:58+10:30",
  "finished_at": "2026-12-17T10:19:58+10:30",
  "duration_s": 0.537495,
  "inputs": {
    "pose2d": {
      "file": "pose2d.h5",
      "sha256": "c4e84988f9ff4bff66aaeaa9bb170798a2411df10c3c376d3f8aacadb4a6e60b"
    },
    "ids": {
      "file": "ids.h5",
      "sha256": "8a2175417eea8b7395ca97cebab91f930c28b2af941d81a4c9f27c03cd049a57"
    },
    "calibration": {
      "file": "calibration.json",
      "sha256": "0e3609cd4ef7a4cb7f75d4b4d9e5f405af874c9b7d4eb9541203203553547cf0"
    }
  },
  "outputs": {
    "pose3d": {
      "file": "pose3d.h5",
      "sha256": "a2ccae4e95cc7c74c6223599da4a86dc9ed2f5963752e5c9bc7945e681a016d6"
    }
  },
  "parameters": {
    "residual_threshold_m": {
      "value": 0.1,
      "source": "default"
    },
    "min_cameras_to_solve": {
      "value": 3,
      "source": "default"
    }
  },
  "fixed": {
    "keypoint_score": {
      "value": 0.3,
      "source": "Pose2Sim's default (likelihood_threshold_triangulation), the value Go2Kin v1 ran, and the value of sessions 5c and 5d"
    },
    "undistort_max_iterations": {
      "value": 100,
      "source": "methods/camera.py UNDISTORT_MAX_ITERATIONS (session 4a; docs/parameters.md)"
    },
    "undistort_tolerance_px": {
      "value": 1e-12,
      "source": "methods/camera.py UNDISTORT_TOLERANCE_PX (session 4a; docs/parameters.md)"
    },
    "round_trip_tolerance_px": {
      "value": 0.01,
      "source": "methods/camera.py ROUND_TRIP_TOLERANCE_PX (session 4a; docs/parameters.md)"
    }
  },
  "models": {},
  "software": {
    "go2kin_core": "0.1.0.dev0",
    "git_commit": "b31bef1a56defcad28ab6cf45670e4bfffdc16ea",
    "git_dirty": false,
    "python": "3.11.18",
    "numpy": "2.4.6",
    "h5py": "3.16.0",
    "opencv": "4.11.0"
  },
  "execution": {},
  "fingerprint": "sha256:e4a6127b103d439c08c35363513f0e107b7a9e50d80f03407ed8070f0e4e1f82",
  "warnings": [],
  "qa": {
    "n_frames": 897,
    "fps": 50.0,
    "n_persons": 2,
    "n_keypoints": 26,
    "points": {
      "person_seen": 44148,
      "solved": 43914,
      "missing_fewer_than_2_available": 127,
      "missing_no_set_passed": 107
    },
    "solved_by_cameras_used": {
      "2": 10852,
      "3": 3279,
      "4": 29783
    },
    "solved_from_fewer_than_available": 271,
    "cameras_left_out": {
      "cam01": 30,
      "cam02": 62,
      "cam03": 85,
      "cam04": 94
    },
    "residual_m": {
      "median": 0.016513081267476082,
      "p95": 0.05879400745034214
    },
    "residual_left_out_m": {
      "median": 0.42615339159965515,
      "p95": 1.508432149887085
    },
    "points_not_undistorted": 0
  }
}
```

### pose3d_filt (gap fill and filter)

Code: `pipeline/pose3d_filt_stage.py`. Output: `pose3d_filt.h5` (`pose3d_filt.md`).

| Block | Content |
| --- | --- |
| `inputs` | `pose3d`: `{file: "pose3d.h5", sha256}`. A failed record lists it only if it was hashed before the failure. pose3d_filt reads no video, calibration or sync. |
| `outputs` | `pose3d_filt`: `{file: "pose3d_filt.h5", sha256}` |
| `parameters` | `cutoff_hz` (Hz, the nominal single-pass cut-off), `max_gap_s` (seconds), `min_cameras_to_keep` (cameras; since 17 Dec 2026, spec 0.2). Defaults and reasons: `docs/parameters.md`. |
| `fixed` | `filter_order`, `min_fragment_samples` (`FIXED["pose3d_filt"]`). Each `{value, source}` (`docs/parameters.md`). |
| `models` | `{}` |
| `software` | `go2kin_core`, `git_commit`, `git_dirty`, `python`, `numpy`, `h5py`, `scipy` (module versions) |
| `execution` | `{}`: the stage runs on the CPU, in the calling process; `device` and `workers` are not used. |
| `qa` | see below |

`qa` (a trajectory is one keypoint of one person over the trial; a fragment, a run of consecutive frames in which it has a value: `pose3d_filt.md`):

| Field | Meaning |
| --- | --- |
| `n_frames`, `fps`, `n_persons`, `n_keypoints` | F, P and K of the file, and the common frame rate (Hz), from `pose3d.h5` |
| `n_cameras` | the cameras of the trial: the length of the camera axis of `pose3d.h5` |
| `min_cameras_to_keep_applied` | the minimum applied by the camera gate, cameras: `min(min_cameras_to_keep, n_cameras)` |
| `max_gap_frames` | the longest gap filled, frames: floor(`max_gap_s` × `fps`) |
| `persons` | one entry per person of the file, in its order; each holds the four fields below |
| `samples` | `masked_below_min_cameras`: solved points of `pose3d.h5` set missing by the camera gate (some of them may come back as interpolated); `measured`: samples in state 1; `interpolated`: samples in state 2; `dropped_in_short_fragments`: points of `pose3d.h5` that passed the gate and are state 0 in the output (dropped with a fragment shorter than `min_fragment_samples`). So, per person, the solved points of `pose3d.h5` = `masked_below_min_cameras` + `measured` + `dropped_in_short_fragments`. Records of spec 0.1 (before 17 Dec 2026) have no gate and no `masked_below_min_cameras`; their `dropped_in_short_fragments` counts every point of `pose3d.h5` that is state 0 in the output. |
| `fragments_dropped` | fragments set missing because they were shorter than `min_fragment_samples` (after the gap fill) |
| `raw_minus_filtered_rms_m` | the quality measure: per frame, the RMS over the keypoints in state 1 of the 3D distance between the point of `pose3d.h5` and the filtered point (metres; interpolated samples are left out). `median`, `p95` (95th percentile) and `max` over the frames that have a value, and `max_frame`, the common frame of the maximum (the first, if tied). Computed from the two files' values as written (float32, read as float64), so a reader gets the same numbers. `null` when the person has no frame with a value. A fast real movement also raises it: a peak means "look here", not "error". |

**Fingerprint:** the SHA-256 of `pose3d.h5`; the parameter values; the `fixed` values (without their sources); `spec_version`; no model hashes; and the version of `scipy` (the filter) (`FINGERPRINT_LIBRARIES`). A change upstream that changes `pose3d.h5` therefore reruns pose3d_filt; a changed `cutoff_hz`, `max_gap_s` or `min_cameras_to_keep` reruns pose3d_filt only.

**Warnings:** none of its own. A failed run adds the error (`"<error type>: <message>"`); a `cutoff_hz` at or above half the frame rate of `pose3d.h5` is such a failure, with the fingerprint and `inputs` filled.

**Example:** the record of the regression run `pose2d_interval4_boxfix` of trial `walk_multiperson_001` (17 Dec 2026, home machine, session 7c, spec_version 0.2), complete.

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.run_record",
  "stage": "pose3d_filt",
  "spec_version": "0.2",
  "run_id": "pose2d_interval4_boxfix",
  "status": "completed",
  "started_at": "2026-12-17T10:19:58+10:30",
  "finished_at": "2026-12-17T10:19:58+10:30",
  "duration_s": 0.107922,
  "inputs": {
    "pose3d": {
      "file": "pose3d.h5",
      "sha256": "a2ccae4e95cc7c74c6223599da4a86dc9ed2f5963752e5c9bc7945e681a016d6"
    }
  },
  "outputs": {
    "pose3d_filt": {
      "file": "pose3d_filt.h5",
      "sha256": "f2b3e0fe8577fb2ebf6f89f7a18e36745aaf54ef3c4ae9c19f70f2e515755dad"
    }
  },
  "parameters": {
    "cutoff_hz": {
      "value": 12.0,
      "source": "default"
    },
    "max_gap_s": {
      "value": 0.2,
      "source": "default"
    },
    "min_cameras_to_keep": {
      "value": 3,
      "source": "default"
    }
  },
  "fixed": {
    "filter_order": {
      "value": 2,
      "source": "as implemented in Pose2Sim and OpenCap (both call it order 4): a 2nd-order Butterworth low-pass run forward and backward"
    },
    "min_fragment_samples": {
      "value": 10,
      "source": "the shortest fragment scipy.signal.filtfilt accepts with its default padding for this filter (3 x (filter_order + 1) = 9 samples, and it needs more than that)"
    }
  },
  "models": {},
  "software": {
    "go2kin_core": "0.1.0.dev0",
    "git_commit": "b31bef1a56defcad28ab6cf45670e4bfffdc16ea",
    "git_dirty": false,
    "python": "3.11.18",
    "numpy": "2.4.6",
    "h5py": "3.16.0",
    "scipy": "1.17.1"
  },
  "execution": {},
  "fingerprint": "sha256:bd590e0e6d7a9d97153513a4ca98821310ed027d59b92259aad3d1787f372ce9",
  "warnings": [],
  "qa": {
    "n_frames": 897,
    "fps": 50.0,
    "n_persons": 2,
    "n_keypoints": 26,
    "n_cameras": 4,
    "min_cameras_to_keep_applied": 3,
    "max_gap_frames": 10,
    "persons": [
      {
        "samples": {
          "masked_below_min_cameras": 0,
          "measured": 23304,
          "interpolated": 18,
          "dropped_in_short_fragments": 0
        },
        "fragments_dropped": 0,
        "raw_minus_filtered_rms_m": {
          "median": 0.00321960951173425,
          "p95": 0.009462200005683728,
          "max": 0.1100942794266255,
          "max_frame": 639
        }
      },
      {
        "samples": {
          "masked_below_min_cameras": 10852,
          "measured": 9758,
          "interpolated": 62,
          "dropped_in_short_fragments": 0
        },
        "fragments_dropped": 0,
        "raw_minus_filtered_rms_m": {
          "median": 0.004712109370793702,
          "p95": 0.01633586167157594,
          "max": 0.02954379358345712,
          "max_frame": 649
        }
      }
    ]
  }
}
```

### ik (inverse kinematics)

Code: `pipeline/ik_stage.py`. Output: `ik.h5` (`ik.md`), and `ik_opensim/`.

| Block | Content |
| --- | --- |
| `inputs` | `pose3d_filt`: `{file: "pose3d_filt.h5", sha256}`; `kinematic_binding`: `{binding, kinematic_model, markers, scaling_setup, ik_setup}`, each `{file, sha256}`, the files of the binding the config names; `model_person<p>`: `{model, record}`, `model_scaled.osim` and `ik_scale.json` of the model folder the stage read for person row p (from `process_trial`, the frozen copy in `inputs/models/person<p>/`), one entry per person solved. A failed record lists what was hashed before the failure. `records/pose2d.json` is read for the keypoint set and not hashed (the pose2d record's own fingerprint covers the pose model). |
| `outputs` | `ik`: `{file: "ik.h5", sha256}`; `ik_opensim`: `{person<p>_mot, person<p>_osim}`, each `{file, sha256}`, for each person with at least one frame solved. `{}` in a failed record. |
| `parameters` | `kinematic_binding`, `keypoint_weight`, `keypoint_weights` (an object, `{}` for none), `lumbar_extension_weight`. Defaults and reasons: `docs/parameters.md`. |
| `fixed` | `accuracy`, `constraint_weight`, `lumbar_extension_target`, `unclamped_coordinates`, `locked_coordinates`, `forces_removed`, `frames_solved`, `first_frame`, `limit_margin` (`FIXED["ik"]`). Each `{value, source}` (`docs/parameters.md`). |
| `models` | `{}`: the scaled models and the binding are identified by their files' hashes in `inputs`. |
| `software` | `go2kin_core`, `git_commit`, `git_dirty`, `python`, `numpy`, `h5py`, `opensim` (the installed distribution's version; the parent process does not import it) |
| `execution` | `child_timeout_rule`: OpenSim runs in one child process per person, one after another, each with a time limit of 60 s + 0.5 s per frame to solve; `child_timeout_s`: `{person<p>: the limit that applied, seconds}`. `device` and `workers` are not used. Not fingerprinted. |
| `qa` | see below |

`qa` (keys in this order; JSON-ready, no NaN):

| Field | Meaning |
| --- | --- |
| `n_frames`, `fps`, `n_persons`, `n_keypoints` | F, P and K of the file, and the common frame rate (Hz), from `pose3d_filt.h5` |
| `n_ik_keypoints`, `n_coordinates`, `n_bodies` | the binding's IK keypoints (20), the model's coordinates (39) and bodies (22) |
| `world_up_axis` | `"z"`: the calibration world's up axis, which the turn to OpenSim's Y-up ground assumes |
| `persons` | one entry per person row of the file, in its order. A person without a model: `{person, model: null, frames_with_person, frames_solved: 0}`. A person with a model: the fields below |
| `person`, `model` | the row; `model`: `folder` (where the stage read it: relative to the run folder when inside it, else absolute), `subject_id` (from `ik_scale.json`, `null` without subject), `model_fit_m` (the RMS, over the scaling pairs, of the difference between this person's median pair distance in this file and the model's `measured_m`, metres: how well this model fits this person; `null` if no pair is shared) |
| `frames_with_person` | frames in which the person has at least one IK keypoint (state 1 or 2) |
| `frames_solved` | frames with all IK keypoints (state 1 or 2): the frames solved |
| `runs_of_frames` | `[first, last]` of each run of consecutive solved frames, inclusive; each run's first frame is assembled from the model's default pose |
| `fit_error_m` | per solved frame, the RMS over the IK keypoints of the distance between the point of `pose3d_filt.h5` and the model keypoint; `median`, `p95`, `max` and `max_frame` (the first, if tied); `null` with no frame solved. Computed from the two files' values as written (float32, read as float64) |
| `keypoint_error_median_m` | per IK keypoint, in file order: the median over the solved frames of that distance; `null` with no frame solved |
| `frames_at_a_limit` | per coordinate still clamped and not locked: the solved frames within `limit_margin` of either of its limits |
| `solve_time_s` | seconds the child spent solving and reading this person's frames (not the model loading) |

**Fingerprint:** the SHA-256 of `pose3d_filt.h5`; the SHA-256 of each file of the binding and of each person's `model_scaled.osim` and `ik_scale.json` (`model_hashes`, keyed `kinematic_binding` and `person<p>`); the parameter values; the `fixed` values (without their sources); `spec_version`; and the version of `opensim` (`FINGERPRINT_LIBRARIES`). So a change upstream that changes `pose3d_filt.h5`, another model or another set of persons reruns ik; a changed ik parameter reruns ik only.

**Warnings:** none of its own. A failed run adds the error (`"<error type>: <message>"`): a model folder that fails `check_ik_scale_folder`, a binding that does not fit the pose file, a model for a person row the file does not have, an OpenSim child that fails or runs out of time.

**Example:** the record of the regression run `pose2d_interval4_boxfix` of trial `P01_test_new_sync` (17 Dec 2026, home machine, session 9f, spec_version 0.1; model scaled on frames 270 to 290, no subject), complete.

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.run_record",
  "stage": "ik",
  "spec_version": "0.1",
  "run_id": "pose2d_interval4_boxfix",
  "status": "completed",
  "started_at": "2026-12-17T23:32:52+10:30",
  "finished_at": "2026-12-17T23:33:25+10:30",
  "duration_s": 33.186203,
  "inputs": {
    "pose3d_filt": {
      "file": "pose3d_filt.h5",
      "sha256": "6986543707fbef21642fec84acfb8a60b7a1962f1870269fb0ada10f0e7acdd6"
    },
    "kinematic_binding": {
      "binding": {
        "file": "binding.json",
        "sha256": "91cc9c1a6ceddf2666e54e93ec12c9682b502b5b219dfd2b35ab5878fad0f8d5"
      },
      "kinematic_model": {
        "file": "RajagopalLaiUhlrich2023.osim",
        "sha256": "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec"
      },
      "markers": {
        "file": "markers.xml",
        "sha256": "304295d0a4b8dd6db15832f1ccbf85bef43ccda2f9645809534d5ec0dce3c13e"
      },
      "scaling_setup": {
        "file": "scaling_setup.xml",
        "sha256": "e13991058f339693f37114ad9153a7d3544d3204d1a1873ad69190f225ab42a5"
      },
      "ik_setup": {
        "file": "ik_setup.xml",
        "sha256": "fed0218acc2c1f4e624698695cc26f561d5eaa1e5798730f265154a2b8454ee2"
      }
    },
    "model_person0": {
      "model": {
        "file": "model_scaled.osim",
        "sha256": "cc18b01fbd4dcfada56b4ce96a7f2781406069e04c08ce937ddfaf57d1318d88"
      },
      "record": {
        "file": "ik_scale.json",
        "sha256": "545b2c601fcd4312f925249cde2598a018ce28f3236019dae3edead992940efb"
      }
    }
  },
  "outputs": {
    "ik": {
      "file": "ik.h5",
      "sha256": "f73700d2b581869b36defb33bab4e2caca8559244a011b6e9478a9197ca8f0a4"
    },
    "ik_opensim": {
      "person0_mot": {
        "file": "ik_opensim_person0.mot",
        "sha256": "89497229b1dc0d696d1156b3eff6c5b6ede4ec67a2f8550f44c91cff19f555ff"
      },
      "person0_osim": {
        "file": "ik_opensim_person0.osim",
        "sha256": "8e03cfaab504802af9e9b53f0719cc7073e0b61e19992a6a447c59f6f37078a7"
      }
    }
  },
  "parameters": {
    "kinematic_binding": {
      "value": "halpe26_rlu2023",
      "source": "default"
    },
    "keypoint_weight": {
      "value": 1.0,
      "source": "default"
    },
    "keypoint_weights": {
      "value": {},
      "source": "default"
    },
    "lumbar_extension_weight": {
      "value": 0.1,
      "source": "default"
    }
  },
  "fixed": {
    "accuracy": {
      "value": 1e-05,
      "source": "OpenSim's default; the value of Pose2Sim, OpenCap and mc-dev"
    },
    "constraint_weight": {
      "value": "infinity",
      "source": "OpenSim's default: the model's constraints are enforced, not weighed"
    },
    "lumbar_extension_target": {
      "value": 0.0,
      "source": "set in code, so that it does not depend on the model's default value"
    },
    "unclamped_coordinates": {
      "value": [
        "pelvis_tilt",
        "pelvis_list",
        "pelvis_rotation",
        "pelvis_tx",
        "pelvis_ty",
        "pelvis_tz",
        "arm_flex_r",
        "arm_add_r",
        "arm_rot_r",
        "arm_flex_l",
        "arm_add_l",
        "arm_rot_l"
      ],
      "source": "pelvis: the model limits heading to +-90 deg and position to a few metres, tuned for gait in a lab; Pose2Sim's model has no pelvis limits and OpenCap widened them. Shoulder: the model's limits (+-90 deg, -120 to 90 deg, +-90 deg) are reached with the arms overhead and then pull the trunk and pelvis off (session 9b); Pose2Sim's model does not clamp them and OpenCap's sets +-10 rad. No shoulder setting removes the arm problem (sessions 9b and 9c); this one keeps it mostly in the arm"
    },
    "locked_coordinates": {
      "value": {
        "pro_sup_r": 1.5708,
        "pro_sup_l": 1.5708
      },
      "source": "one keypoint on the forearm cannot observe its rotation; left free, the solver uses it to follow wrist noise. The value is cosmetic. mc-dev locks it; Pagnon et al. 2022 locked it at 90 deg"
    },
    "forces_removed": {
      "value": true,
      "source": "forces are not used by inverse kinematics; the result is bit-identical and the model loads twice as fast (session 9a). OpenCap removes them"
    },
    "frames_solved": {
      "value": "all IK keypoints present (state 1 or 2)",
      "source": "Pose2Sim, OpenCap and mc-dev have no rule: each fills or trims its data first so that the solver never sees a missing point. Requiring all keypoints is the equivalent that invents no data. With one keypoint removed the rest of the body moved by more than 10 deg on 59 of 200 frames (session 9a, shoulder clamped), so a looser rule needs its own test"
    },
    "first_frame": {
      "value": "assembled from the model's default pose",
      "source": "each run of frames starts from the default pose; on the regression trials the first frame's error was 0.75 to 1.17 times its run's median (session 9a)"
    },
    "limit_margin": {
      "value": 1.0,
      "source": "the solver approaches a limit without reaching it (session 9a)"
    }
  },
  "models": {},
  "software": {
    "go2kin_core": "0.1.0.dev0",
    "git_commit": "dcca3257e8fb90e5fdb6832d57d2ba474b284e42",
    "git_dirty": false,
    "python": "3.11.18",
    "numpy": "2.4.6",
    "h5py": "3.16.0",
    "opensim": "4.6"
  },
  "execution": {
    "child_timeout_rule": "60 s + 0.5 s per frame to solve, per person; one child process per person with a model, one after another",
    "child_timeout_s": {
      "person0": 495.5
    }
  },
  "fingerprint": "sha256:57a791db4ef3a6b8c331a0f5fffdecba6e119daea653f1c277057b39d153b0f9",
  "warnings": [],
  "qa": {
    "n_frames": 873,
    "fps": 100.0,
    "n_persons": 1,
    "n_keypoints": 26,
    "n_ik_keypoints": 20,
    "n_coordinates": 39,
    "n_bodies": 22,
    "world_up_axis": "z",
    "persons": [
      {
        "person": 0,
        "model": {
          "folder": "inputs/models/person0",
          "subject_id": null,
          "model_fit_m": 0.011101330016948682
        },
        "frames_with_person": 871,
        "frames_solved": 871,
        "runs_of_frames": [
          [
            0,
            870
          ]
        ],
        "fit_error_m": {
          "median": 0.02664456669915068,
          "p95": 0.037306436322668335,
          "max": 0.042944962125725704,
          "max_frame": 388
        },
        "keypoint_error_median_m": {
          "left_shoulder": 0.025567530450859435,
          "right_shoulder": 0.027129434529673126,
          "left_elbow": 0.008688702678457828,
          "right_elbow": 0.00963999264124908,
          "left_wrist": 0.008471072473563948,
          "right_wrist": 0.012092034625229954,
          "left_hip": 0.014931271240483495,
          "right_hip": 0.01575437550185091,
          "left_knee": 0.024191558578884557,
          "right_knee": 0.020148409070158822,
          "left_ankle": 0.017314560823826007,
          "right_ankle": 0.019054867930243954,
          "neck": 0.02409797679431256,
          "hip": 0.017508562588829688,
          "left_big_toe": 0.013193373930663244,
          "right_big_toe": 0.0098978878600905,
          "left_small_toe": 0.020273728611828724,
          "right_small_toe": 0.017968071084732275,
          "left_heel": 0.05314077140912252,
          "right_heel": 0.04676811565851786
        },
        "frames_at_a_limit": {
          "hip_flexion_r": 0,
          "hip_adduction_r": 0,
          "hip_rotation_r": 90,
          "knee_angle_r": 7,
          "ankle_angle_r": 0,
          "hip_flexion_l": 0,
          "hip_adduction_l": 0,
          "hip_rotation_l": 116,
          "knee_angle_l": 28,
          "ankle_angle_l": 0,
          "lumbar_extension": 0,
          "lumbar_bending": 0,
          "lumbar_rotation": 0,
          "elbow_flex_r": 0,
          "elbow_flex_l": 0
        },
        "solve_time_s": 31.30197619786486
      }
    ]
  }
}
```
