"""Detection and 2D pose, frame by frame: the processing step of the pose2d stage."""

from dataclasses import dataclass

import numpy as np

from go2kin_core.methods.boxes import propagated_boxes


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


def estimate_poses(frames, detector, pose_model, detection_interval, box_expansion, box_keypoint_score,
                   image_size):
    """Detection and 2D pose for every frame of one video (ours: the frame loop of rtmlib 0.0.16
    PoseTracker's no-tracking branch, tools/solution/pose_tracker.py:223-258, without its
    detector-exception swallowing, and with our rule for the boxes between detector frames,
    session 6b, methods/boxes.py propagated_boxes).

    frames             : iterable of uint8 (H, W, 3) BGR images, in frame order
    detector           : callable frame -> float (n, 4) boxes x1, y1, x2, y2 (pixels); n may be 0
    pose_model         : callable (frame, boxes) -> keypoints float (n, K, 2) pixels, scores float (n, K)
    detection_interval : int >= 1; the detector runs on frames 0, N, 2N, ...
    box_expansion      : float, enlargement of propagated boxes about their centre (unitless)
    box_keypoint_score : float, pose model score; only keypoints scoring at least this build a propagated box
    image_size         : (W, H) of the video, pixels; propagated boxes are clipped to it. Used only by the
                         box rule; the frames are not checked against it.
    returns            : list of FramePoses, one per frame

    Frame i: on a detection frame the detector gives the boxes (bbox_source 1). Otherwise each
    pose of the previous frame gives a box by propagated_boxes, from its raw keypoints and scores
    (bbox_source 0). A pose with no box gets no pose on this frame, so it is not carried forward
    until the next detector frame; the other poses keep their order. With no box, the pose model
    is not called (rtmlib's RTMPose would then run on the whole image). Slots keep the detector's
    order, then the previous frame's order.
    """
    if isinstance(detection_interval, bool) or not isinstance(detection_interval, int) or detection_interval < 1:
        raise ValueError(f"detection_interval must be an integer >= 1, got {detection_interval!r}")
    results = []
    previous_keypoints, previous_scores = np.zeros((0, 0, 2)), np.zeros((0, 0))
    for i, frame in enumerate(frames):
        if i % detection_interval == 0:
            boxes = detector(frame)                   # passed on unchanged, as rtmlib does
            bbox_source = 1
        elif len(previous_keypoints) > 0:
            boxes, has_box = propagated_boxes(previous_keypoints, previous_scores, box_keypoint_score,
                                              box_expansion, image_size)
            boxes = boxes[has_box]                    # poses with no box are dropped; the others keep their order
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
        previous_keypoints, previous_scores = keypoints, scores   # raw keypoints, as rtmlib propagates them
    return results
