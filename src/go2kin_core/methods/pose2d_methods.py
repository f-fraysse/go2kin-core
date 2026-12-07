"""Detection and 2D pose, frame by frame: the processing step of the pose2d stage."""

from dataclasses import dataclass

import numpy as np

from go2kin_core.methods.boxes import box_from_keypoints


@dataclass
class FramePoses:
    """Detections of one frame, as the models returned them.

    boxes       : float (n, 4), boxes the pose model ran on, x1, y1, x2, y2, pixels
    bbox_source : 1 = boxes from the detector, 0 = propagated from the previous frame
    keypoints   : float (n, K, 2), pixels, raw (low-score keypoints keep rtmlib's invented location)
    scores      : float (n, K), pose model confidences
    """

    boxes: np.ndarray
    bbox_source: int
    keypoints: np.ndarray
    scores: np.ndarray


def estimate_poses(frames, detector, pose_model, detection_interval, box_expansion):
    """Detection and 2D pose for every frame of one video (ours; reproduces rtmlib 0.0.16
    PoseTracker's no-tracking branch, tools/solution/pose_tracker.py:223-258, without its
    detector-exception swallowing).

    frames             : iterable of uint8 (H, W, 3) BGR images, in frame order
    detector           : callable frame -> float (n, 4) boxes x1, y1, x2, y2 (pixels); n may be 0
    pose_model         : callable (frame, boxes) -> keypoints float (n, K, 2) pixels, scores float (n, K)
    detection_interval : int >= 1; the detector runs on frames 0, N, 2N, ...
    box_expansion      : float, enlargement of propagated boxes about their centre
    returns            : list of FramePoses, one per frame

    Frame i: on a detection frame the detector gives the boxes (bbox_source 1); otherwise
    each box is box_from_keypoints of the previous frame's raw keypoints (bbox_source 0).
    With no box, the pose model is not called (rtmlib's RTMPose would then run on the
    whole image). Slots keep the detector's order, then the previous frame's order.
    """
    if isinstance(detection_interval, bool) or not isinstance(detection_interval, int) or detection_interval < 1:
        raise ValueError(f"detection_interval must be an integer >= 1, got {detection_interval!r}")
    results = []
    previous_keypoints = np.zeros((0, 0, 2))
    for i, frame in enumerate(frames):
        if i % detection_interval == 0:
            boxes = detector(frame)                   # passed on unchanged, as rtmlib does
            bbox_source = 1
        elif len(previous_keypoints) > 0:
            boxes = box_from_keypoints(previous_keypoints, box_expansion)
            bbox_source = 0
        else:
            boxes = np.zeros((0, 4))
            bbox_source = 0

        if len(boxes) == 0:
            keypoints, scores = np.zeros((0, 0, 2)), np.zeros((0, 0))
        else:
            keypoints, scores = pose_model(frame, boxes)
            keypoints, scores = np.asarray(keypoints), np.asarray(scores)
            if keypoints.shape[0] != len(boxes) or scores.shape[0] != len(boxes):
                raise ValueError(f"frame {i}: the pose model returned {keypoints.shape[0]} poses "
                                 f"for {len(boxes)} boxes")
        results.append(FramePoses(boxes=np.asarray(boxes).reshape(len(boxes), 4), bbox_source=bbox_source,
                                  keypoints=keypoints, scores=scores))
        previous_keypoints = keypoints                # raw, as rtmlib propagates them
    return results
