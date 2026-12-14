"""Bounding boxes from keypoints: the boxes the pose model runs in between detector frames."""

import warnings

import numpy as np


def box_from_keypoints(keypoints, expansion):
    """Box around each pose's keypoints, enlarged about its centre.

    Source: the extent and enlargement of rtmlib 0.0.16 `pose_to_bbox`
    (tools/solution/pose_tracker.py:105-123, Apache-2.0), with the same operations in the
    same order. NaN keypoints are left out of the extent; a pose with no finite keypoint
    gets a NaN box. Which keypoints enter is decided by the caller (propagated_boxes).

    keypoints : float (N, K, 2), x, y of each keypoint, pixels, original image; NaN = left out
    expansion : float, factor applied to the box width and height about its centre (unitless)
    returns   : float64 (N, 4), x1, y1, x2, y2, pixels; not clipped to the image.
                float64, not float32: these boxes are fed back to the pose model, and
                rtmlib keeps them in float64.
    """
    keypoints = np.asarray(keypoints, dtype=np.float64)
    if keypoints.shape[0] == 0:
        return np.zeros((0, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # a pose with no finite keypoint -> NaN box
        low = np.nanmin(keypoints, axis=1)                # (N, 2): x_min, y_min
        high = np.nanmax(keypoints, axis=1)               # (N, 2): x_max, y_max
    centre = (low + high) / 2                             # (N, 2)
    return np.concatenate([centre - (centre - low) * expansion,
                           centre + (high - centre) * expansion], axis=1)  # (N, 4)


def clip_boxes_to_image(boxes, image_size):
    """Boxes clipped to the image, [0, W] x [0, H] (ours).

    boxes      : float (N, 4), x1, y1, x2, y2, pixels
    image_size : (W, H), image width and height, pixels
    returns    : float64 (N, 4), x in [0, W], y in [0, H]; NaN stays NaN
    """
    width, height = image_size
    clipped = np.array(boxes, dtype=np.float64, copy=True).reshape(-1, 4)
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, width)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, height)
    return clipped


def propagated_boxes(keypoints, scores, min_score, expansion, image_size):
    """Box of each pose on the frame after, rebuilt from its keypoints (ours, session 6b).

    The rule, step by step:
      1. keep the keypoints scoring at least min_score;
      2. take the smallest and largest x and y of those keypoints;
      3. enlarge that box `expansion` times about its centre;
      4. clip it to the image, [0, W] x [0, H];
      5. if no keypoint was kept, or the clipped box has no width or no height (which
         includes a box wholly outside the image), the pose has no box.

    This departs from rtmlib 0.0.16 `pose_to_bbox`, which takes all keypoints whatever their
    score and does not clip: in session 6b, low-scoring keypoints the pose model placed outside
    the image made those boxes grow frame after frame at the image edge (up to 1,405 px beyond it).

    keypoints  : float (N, K, 2), raw keypoints of the previous frame, pixels, original image
    scores     : float (N, K), their pose model scores
    min_score  : float, pose model score; keypoints scoring at least this enter the box
    expansion  : float, factor applied to the box width and height about its centre (unitless)
    image_size : (W, H), image width and height, pixels
    returns    : boxes   float64 (N, 4), x1, y1, x2, y2, pixels, clipped; NaN where no keypoint was kept
                 has_box bool (N,), True where the pose has a box (step 5)
    """
    keypoints = np.asarray(keypoints, dtype=np.float64)
    kept = np.asarray(scores) >= min_score                                # (N, K)   step 1
    kept_keypoints = np.where(kept[..., None], keypoints, np.nan)         # (N, K, 2)
    boxes = box_from_keypoints(kept_keypoints, expansion)                 # (N, 4)   steps 2-3
    boxes = clip_boxes_to_image(boxes, image_size)                        # (N, 4)   step 4
    with np.errstate(invalid="ignore"):
        has_box = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])  # (N,)  step 5; NaN -> False
    return boxes, has_box
