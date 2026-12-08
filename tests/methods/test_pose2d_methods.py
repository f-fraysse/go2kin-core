import numpy as np
import pytest

from go2kin_core.methods.boxes import box_from_keypoints
from go2kin_core.methods.pose2d_methods import estimate_poses
from go2kin_core.pipeline.method_parameters import FIXED
from tests.pipeline import fakes
from tests.pipeline.fakes import TWO_BOXES, Recorder, frames

BOX_EXPANSION = FIXED["pose2d"]["box_expansion"]["value"]


def test_detector_runs_only_every_n_frames():
    rec = Recorder({i: TWO_BOXES for i in range(12)})
    out = estimate_poses(frames(10), rec.detector, rec.pose, 4, BOX_EXPANSION)
    assert rec.detector_frames == [0, 4, 8]
    assert [fr.bbox_source for fr in out] == [1, 0, 0, 0, 1, 0, 0, 0, 1, 0]


def test_propagated_boxes_come_from_previous_raw_keypoints():
    rec = Recorder({0: TWO_BOXES})
    out = estimate_poses(frames(4), rec.detector, rec.pose, 4, BOX_EXPANSION)
    for i in (1, 2, 3):
        expected = box_from_keypoints(rec.pose_outputs[i - 1], BOX_EXPANSION)
        np.testing.assert_array_equal(rec.pose_calls[i][1], expected)
        np.testing.assert_array_equal(out[i].boxes, expected)
    # the raw keypoint with score 0 sits off the box: leaving it out would give another box
    without_low = np.delete(rec.pose_outputs[0], fakes.LOW_SCORE_KEYPOINT, axis=1)
    assert not np.array_equal(box_from_keypoints(without_low, BOX_EXPANSION), rec.pose_calls[1][1])


def test_slots_keep_detector_order():
    rec = Recorder({0: TWO_BOXES[::-1]})
    out = estimate_poses(frames(1), rec.detector, rec.pose, 1, BOX_EXPANSION)
    np.testing.assert_array_equal(out[0].boxes, np.array(TWO_BOXES[::-1], dtype=np.float32))


def test_pose_model_never_called_without_boxes():
    # detections on frames 0 and 4 only; frames 2-3 and 5 have no box (detector or propagated)
    rec = Recorder({0: TWO_BOXES, 3: TWO_BOXES})
    out = estimate_poses(frames(6), rec.detector, rec.pose, 2, BOX_EXPANSION)
    assert rec.detector_frames == [0, 2, 4]
    assert [i for i, _ in rec.pose_calls] == [0, 1]
    assert [len(fr.boxes) for fr in out] == [2, 2, 0, 0, 0, 0]


def test_detector_returning_flat_empty_array():
    out = estimate_poses(frames(2), lambda f: np.array([]), Recorder({}).pose, 1, BOX_EXPANSION)
    assert [len(fr.boxes) for fr in out] == [0, 0]


def test_pose_model_returning_wrong_count_raises():
    with pytest.raises(ValueError, match="returned 1 poses for 2 boxes"):
        estimate_poses(frames(1), lambda f: np.array(TWO_BOXES, float),
                       lambda f, b: (np.zeros((1, 3, 2)), np.zeros((1, 3))), 1, BOX_EXPANSION)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_bad_detection_interval(bad):
    with pytest.raises(ValueError, match="detection_interval"):
        estimate_poses(frames(1), None, None, bad, BOX_EXPANSION)
