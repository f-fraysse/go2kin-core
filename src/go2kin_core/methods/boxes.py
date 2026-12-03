"""Bounding boxes from keypoints."""

import numpy as np


def box_from_keypoints(keypoints, expansion):
    """Box around each pose's keypoints, enlarged about its centre.

    Source: rtmlib 0.0.16 `pose_to_bbox` (tools/solution/pose_tracker.py:105-123,
    Apache-2.0), reproduced with the same operations in the same order, so that
    boxes propagated between detection frames (detection_interval > 1) match v1
    bit for bit. All K keypoints are used, whatever their score.

    keypoints : float (N, K, 2), x, y of each keypoint, pixels, original image
    expansion : float, factor applied to the box width and height about its centre (unitless)
    returns   : float64 (N, 4), x1, y1, x2, y2, pixels; not clipped to the image.
                float64, not float32: these boxes are fed back to the pose model, and
                rtmlib keeps them in float64.
    """
    keypoints = np.asarray(keypoints, dtype=np.float64)
    low = keypoints.min(axis=1)                       # (N, 2): x_min, y_min
    high = keypoints.max(axis=1)                      # (N, 2): x_max, y_max
    centre = (low + high) / 2                         # (N, 2)
    return np.concatenate([centre - (centre - low) * expansion,
                           centre + (high - centre) * expansion], axis=1)  # (N, 4)
