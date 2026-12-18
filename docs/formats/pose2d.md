# pose2d.h5 format (output of the pose2d stage), schema_version 0.1

## Purpose

The pose2d stage (detection and 2D pose) writes one `pose2d.h5` per run. It holds every person detection and its 2D pose in every frame of every camera, as the detector and the pose model produced them. The defaults are YOLOX-x and RTMPose-x (HALPE_26). YOLOX-m and RTMPose-m (rtmlib's `balanced` mode) also have facts files in `src/go2kin_core/models/`, and the config's `detector_model` and `pose_model` select them. Association reads it.

The file holds raw model output only:

- **No identities.** A detection is not yet a person; association assigns identities.
- **No filtering.** The pose2d stage adds no filter of its own: nothing is removed for low score, small size or overlap (P2), except that between detector frames a pose whose rebuilt box is empty gets no pose (Rules, Detection interval). The one exception is inside the detector: YOLOX's score threshold and its non-maximum suppression (NMS) of overlapping boxes are part of how it produces boxes, and their values go in the run record. RTMPose returns all K keypoints for every box it is given. Any further threshold is applied later and recorded there.
- **No sync.** Each camera keeps its own frame numbers; offsets from `sync.json` are applied downstream.
- **No undistortion.** Coordinates are in the original image.
- **No provenance beyond the essentials.** Models, hashes, parameters and software versions go in the stage's JSON run record, next to this file.

## Conventions

- **Cameras** are keyed by camera ID (`cam01`, `cam02`, …), the same IDs as in `calibration.json` and `sync.json`. One HDF5 group per camera.
- **Frames** are that camera's own frame indices: 0 is the first frame of its video file, before any sync offset. Cameras may have different frame counts.
- **Coordinates** are pixels in the original image: origin at the top-left, x to the right, y down, pixel centres at integer coordinates (OpenCV convention). No undistortion, no resizing.
- **Types:** float32 for coordinates and scores, integers for counts and flags.
- **Missing values:** NaN for coordinates and scores, -1 for flags (data conventions in `CLAUDE.md`).
- Strings (attributes) are UTF-8.

## Layout

Padded arrays, one group per camera. F = that camera's frame count; D = the largest number of detections in any of its frames (D may differ between cameras, and may be 0); K = the number of keypoints, the length of keypoint_names (26 for HALPE_26).

```
pose2d.h5
├── attrs   kind = "go2kin.pose2d"
│          schema_version = "0.1"
│          keypoint_set = "HALPE_26"
│          keypoint_names = [K strings, in array order]
│          coordinates = "pixels, original image, origin top-left, x right, y down"
│          cameras = ["cam01", "cam02", "cam03", "cam04", …]   one per camera, any number
├── cam01/
│   ├── attrs   image_size = [1920, 1080]      width, height (px)
│   │          fps = 100.0                    from the video header
│   │          n_frames = 875                 = F
│   │          video_sha256 = "…"            the video these poses come from
│   │          video_file = "P01_test_new_sync_cam01.mp4"   its file name, no folder
│   ├── n_detections     int32    (F,)
│   ├── keypoints        float32  (F, D, K, 2)
│   ├── keypoint_scores  float32  (F, D, K)
│   ├── bboxes           float32  (F, D, 4)
│   ├── bbox_scores      float32  (F, D)
│   └── bbox_source      int8     (F, D)
├── cam02/  …
```

| Dataset | Type | Shape | Meaning | Empty slot |
| --- | --- | --- | --- | --- |
| `n_detections` | int32 | (F,) | Number of detections in frame f; 0 = none | never empty |
| `keypoints` | float32 | (F, D, K, 2) | x, y of each keypoint, pixels | NaN |
| `keypoint_scores` | float32 | (F, D, K) | Pose model confidence per keypoint, as returned | NaN |
| `bboxes` | float32 | (F, D, 4) | Box the pose model ran in: x1, y1, x2, y2, pixels | NaN |
| `bbox_scores` | float32 | (F, D) | Detector confidence; NaN for now (see Rules) | NaN |
| `bbox_source` | int8 | (F, D) | 1 = box from the detector, 0 = propagated from the previous frame's keypoints | -1 |

Datasets are chunked along frames and gzip-compressed, so the NaN padding costs almost nothing on disk.

## Rules

**Detection slots, not persons.** The second axis indexes detections within a frame. Slot order carries no meaning, and slot 2 in frame f is unrelated to slot 2 in frame f+1. Identities across frames and cameras come from association. Within frame f, slots `0 … n_detections[f] - 1` are filled and the rest are padding.

**Empty frames.** A frame with no detection has `n_detections[f] = 0` and every slot empty (NaN, `bbox_source` = -1). Every frame of the video has an entry.

**Detection interval.** The detector runs every `detection_interval` frames (run record; default 4: the detector runs on frames 0, 4, 8, …; 1 = every frame). On the frames in between, the box of each pose is rebuilt from that pose's keypoints in the previous frame (`methods/boxes.py`, `propagated_boxes`):

1. keep the keypoints scoring at least `box_keypoint_score` (0.3);
2. take the smallest and largest x and y of those keypoints;
3. enlarge that box `box_expansion` (1.25) times about its centre;
4. clip it to the image, [0, W] × [0, H];
5. if no keypoint was kept, or the clipped box has no width or no height (which includes a box wholly outside the image), the pose has no box: it gets no pose on this frame and is not carried forward until the next detector frame.

The rebuilt boxes have `bbox_source` = 0. They fill the slots in the previous frame's order; a pose with no box leaves no slot, and the poses after it move up. The record's `qa` counts these poses per camera (`poses_without_box`). A person who enters between two detection frames appears only from the next detection frame (at the default interval 4, up to 3 frames late).

This rule is ours (session 6b). Until pose2d `spec_version` 0.2 the box was rtmlib 0.0.16's `pose_to_bbox`: all K keypoints, whatever their score, enlarged 1.25×, not clipped. Low-scoring keypoints that the pose model placed outside the image then made the box grow far beyond the image, frame after frame, at the image edge. At `detection_interval` 1 no box is rebuilt, and the rule never acts.

**What is clipped and kept.** Detector boxes and keypoints are not clipped: keypoints may lie beyond the image. Only a rebuilt box is clipped to the image (Detection interval). Small boxes, overlapping detections and low scores are all kept; the score gate only decides which keypoints build a rebuilt box.

**Keypoints with a score of 0 or less.** rtmlib marks them by setting their location to -1 before rescaling to image pixels, which turns them into a plausible-looking point near the top-left of the box. The pose2d stage sets their coordinates to NaN just before writing and keeps their score, so no invented point reaches the file. The writer and the reader both reject a file in which such a keypoint has coordinates.

**Scores.**

- `keypoint_scores` are the pose model's confidences exactly as it returns them: not probabilities, not normalised or clipped to [0, 1]; their range depends on the model.
- `bbox_scores` are NaN in this version: rtmlib computes detector scores but does not return them. A [pull request](https://github.com/Tau-J/rtmlib/pull/86) adding an opt-in return_scores to rtmlib has been submitted upstream; once it is merged, the scores are filled in. The field is kept so that the layout does not change when they become available. Propagated boxes (`bbox_source` = 0) will always have a NaN detector score.

**Why padded, not flat.** Padded arrays follow the axis order used across the pipeline (frames, then detections or persons, then keypoints, then x, y) and need no index logic to read. A flat layout with a per-frame start index only saves space in long, crowded recordings, and compression already removes most of the padding. `schema_version` allows a change if that ever matters.

## Reading it

Python (h5py), the detections of one frame:

```python
import h5py

with h5py.File("pose2d.h5", "r") as f:
    names = list(f.attrs["keypoint_names"])
    cam = f["cam01"]
    n = cam["n_detections"][:]                 # (F,)
    kp = cam["keypoints"][:]                   # (F, D, K, 2)
    frame = 120
    poses = kp[frame, :n[frame]]               # (n[frame], K, 2)
```

MATLAB reads HDF5 in column-major order, so the dimensions come back reversed: `keypoints` is 2 × K × D × F, and indices start at 1.

```matlab
kp = h5read('pose2d.h5', '/cam01/keypoints');     % 2 x K x D x F
n  = h5read('pose2d.h5', '/cam01/n_detections');  % F x 1
f  = 121;                                         % frame 120 in Python
poses = kp(:, :, 1:n(f), f);                      % 2 x K x n(f)
names = h5readatt('pose2d.h5', '/', 'keypoint_names');
```

## Keypoint order

The file defines its own keypoints: `keypoint_set` names the convention (HALPE_26 for the current model) and `keypoint_names` lists the names in array order. Readers use those attributes; nothing in the format assumes a particular model.

## Notes

- **Chunk size and compression level.** Chunks of 256 frames, gzip level 4. At these file sizes the values make no practical difference. Session 2 logs one trial's file size and write time as a sanity check.
- **`detection_interval` is not stored in this file.** It is a processing parameter, not a property of the camera or the data, so it stays in the run record with every other parameter.
