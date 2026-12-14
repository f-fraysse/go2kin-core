import numpy as np
import pytest

from go2kin_core.methods.boxes import box_from_keypoints, propagated_boxes
from go2kin_core.methods.pose2d_methods import estimate_poses
from go2kin_core.pipeline.method_parameters import FIXED
from tests.pipeline import fakes
from tests.pipeline.fakes import RECORDER_IMAGE_SIZE, TWO_BOXES, Recorder, frames

BOX_EXPANSION = FIXED["pose2d"]["box_expansion"]["value"]
BOX_KEYPOINT_SCORE = FIXED["pose2d"]["box_keypoint_score"]["value"]
RULE = (BOX_EXPANSION, BOX_KEYPOINT_SCORE, RECORDER_IMAGE_SIZE)     # the last three arguments of estimate_poses


def test_detector_runs_only_every_n_frames():
    rec = Recorder({i: TWO_BOXES for i in range(12)})
    out = estimate_poses(frames(10), rec.detector, rec.pose, 4, *RULE)
    assert rec.detector_frames == [0, 4, 8]
    assert [fr.bbox_source for fr in out] == [1, 0, 0, 0, 1, 0, 0, 0, 1, 0]


def test_propagated_boxes_come_from_previous_raw_keypoints_and_scores():
    rec = Recorder({0: TWO_BOXES})
    out = estimate_poses(frames(4), rec.detector, rec.pose, 4, *RULE)
    for i in (1, 2, 3):
        previous_scores = fakes.fake_pose(None, rec.pose_calls[i - 1][1])[1]
        expected, has_box = propagated_boxes(rec.pose_outputs[i - 1], previous_scores, BOX_KEYPOINT_SCORE,
                                             BOX_EXPANSION, RECORDER_IMAGE_SIZE)
        assert has_box.all()
        np.testing.assert_array_equal(rec.pose_calls[i][1], expected)
        np.testing.assert_array_equal(out[i].boxes, expected)
    # the raw keypoint with score 0 sits off the box: it is left out, so the box is that of the other keypoints
    without_low = np.delete(rec.pose_outputs[0], fakes.LOW_SCORE_KEYPOINT, axis=1)
    np.testing.assert_array_equal(box_from_keypoints(without_low, BOX_EXPANSION), rec.pose_calls[1][1])


def test_slots_keep_detector_order():
    rec = Recorder({0: TWO_BOXES[::-1]})
    out = estimate_poses(frames(1), rec.detector, rec.pose, 1, *RULE)
    np.testing.assert_array_equal(out[0].boxes, np.array(TWO_BOXES[::-1], dtype=np.float32))


def test_pose_model_never_called_without_boxes():
    # detections on frames 0 and 4 only; frames 2-3 and 5 have no box (detector or propagated)
    rec = Recorder({0: TWO_BOXES, 3: TWO_BOXES})
    out = estimate_poses(frames(6), rec.detector, rec.pose, 2, *RULE)
    assert rec.detector_frames == [0, 2, 4]
    assert [i for i, _ in rec.pose_calls] == [0, 1]
    assert [len(fr.boxes) for fr in out] == [2, 2, 0, 0, 0, 0]


def test_detector_returning_flat_empty_array():
    out = estimate_poses(frames(2), lambda f: np.array([]), Recorder({}).pose, 1, *RULE)
    assert [len(fr.boxes) for fr in out] == [0, 0]


def test_pose_model_returning_wrong_count_raises():
    with pytest.raises(ValueError, match="returned 1 poses for 2 boxes"):
        estimate_poses(frames(1), lambda f: np.array(TWO_BOXES, float),
                       lambda f, b: (np.zeros((1, 3, 2)), np.zeros((1, 3))), 1, *RULE)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_bad_detection_interval(bad):
    with pytest.raises(ValueError, match="detection_interval"):
        estimate_poses(frames(1), None, None, bad, *RULE)


# --- the rule for boxes rebuilt between detector frames ---------------------------------------

def growing_pose(frame, boxes):
    """A pose model that makes rtmlib's box grow at each frame: 24 keypoints within +-0.5 of the box's
    half-size, scoring 0.9, and two scoring 0.05 at the corners of the crop rtmlib pads by 1.25."""
    boxes = np.asarray(boxes, dtype=np.float64)
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2                                    # (n, 2)
    half = (boxes[:, 2:] - boxes[:, :2]) / 2                                      # (n, 2)
    t = np.linspace(-0.5, 0.5, 24)[None, :, None]                                 # (1, 24, 1)
    inner = centre[:, None] + t * half[:, None]                                   # (n, 24, 2)
    corners = centre[:, None] + np.array([-1.25, 1.25])[None, :, None] * half[:, None]   # (n, 2, 2)
    keypoints = np.concatenate([inner, corners], axis=1)                          # (n, 26, 2)
    scores = np.concatenate([np.full((len(boxes), 24), 0.9), np.full((len(boxes), 2), 0.05)], axis=1)
    return keypoints, scores


def test_rebuilt_boxes_stay_inside_the_image_over_three_frames():
    image = (1920, 1080)
    edge_box = np.array([[1672.0, 3.0, 1920.0, 1062.0]])                         # a subject cut by the right edge
    calls = []

    def pose(frame, boxes):
        calls.append(np.array(boxes))
        return growing_pose(frame, boxes)

    out = estimate_poses(frames(4), lambda f: edge_box, pose, 4, BOX_EXPANSION, BOX_KEYPOINT_SCORE, image)
    for fr in out[1:]:
        assert fr.bbox_source == 0 and len(fr.boxes) == 1
        x1, y1, x2, y2 = fr.boxes[0]
        assert 0 <= x1 < x2 <= image[0] and 0 <= y1 < y2 <= image[1]
    # rtmlib's rule (all keypoints, not clipped) would leave the image after one frame
    keypoints0, _ = growing_pose(None, edge_box)
    assert box_from_keypoints(keypoints0, BOX_EXPANSION)[0, 2] > image[0]


def test_a_pose_with_no_box_is_dropped_until_the_next_detector_frame():
    # pose 0 scores under the gate everywhere, pose 1 does not; frame 4 is the next detector frame
    def pose(frame, boxes):
        keypoints, scores = fakes.fake_pose(frame, boxes)
        low = np.isclose(np.asarray(boxes)[:, 0], TWO_BOXES[0][0])                # the pose of TWO_BOXES[0]
        scores[low] = 0.1
        calls.append((int(frame[0, 0, 0]), np.array(boxes)))
        return keypoints, scores

    calls = []
    detector = Recorder({0: TWO_BOXES, 4: TWO_BOXES}).detector
    out = estimate_poses(frames(6), detector, pose, 4, *RULE)
    assert [len(fr.boxes) for fr in out] == [2, 1, 1, 1, 2, 1]
    # frame 1: the surviving pose (from slot 1) moves to slot 0 and is the only one the model sees
    assert [len(b) for _, b in calls] == [2, 1, 1, 1, 2, 1]
    assert out[1].boxes[0, 0] > TWO_BOXES[1][0] - 10                             # pose 1's box, not pose 0's


def test_no_pose_model_call_when_every_pose_has_no_box():
    def pose(frame, boxes):
        keypoints, scores = fakes.fake_pose(frame, boxes)
        calls.append(int(frame[0, 0, 0]))
        return keypoints, np.full_like(scores, 0.1)

    calls = []
    out = estimate_poses(frames(5), Recorder({0: TWO_BOXES, 4: TWO_BOXES}).detector, pose, 4, *RULE)
    assert calls == [0, 4]
    assert [len(fr.boxes) for fr in out] == [2, 0, 0, 0, 2]
    assert [fr.bbox_source for fr in out] == [1, 0, 0, 0, 1]


def test_at_interval_one_the_box_rule_never_acts():
    boxes = {i: TWO_BOXES for i in range(0, 6, 2)}
    runs = []
    for score, image in ((BOX_KEYPOINT_SCORE, RECORDER_IMAGE_SIZE), (2.0, (1, 1))):
        rec = Recorder(boxes)
        runs.append((estimate_poses(frames(6), rec.detector, rec.pose, 1, BOX_EXPANSION, score, image),
                     rec.pose_calls))
    (out_a, calls_a), (out_b, calls_b) = runs
    assert len(out_a) == len(out_b) == 6
    for a, b in zip(out_a, out_b):
        assert a.bbox_source == b.bbox_source == 1
        for name in ("boxes", "keypoints", "scores"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert [i for i, _ in calls_a] == [i for i, _ in calls_b] == [0, 2, 4]
