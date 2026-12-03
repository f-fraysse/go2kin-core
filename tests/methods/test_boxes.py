import numpy as np

from go2kin_core.methods.boxes import box_from_keypoints


def test_hand_values():
    keypoints = np.array([[[10.0, 20.0], [30.0, 60.0], [20.0, 40.0]],
                          [[0.0, 0.0], [4.0, 2.0], [-4.0, -2.0]]])            # (2, 3, 2)
    boxes = box_from_keypoints(keypoints, 1.25)
    # person 0: x 10..30 (centre 20, half-width 10 -> 12.5), y 20..60 (centre 40, half-height 20 -> 25)
    # person 1: x -4..4 (centre 0, half 4 -> 5), y -2..2 (centre 0, half 2 -> 2.5); negatives kept
    np.testing.assert_array_equal(boxes, [[7.5, 15.0, 32.5, 65.0], [-5.0, -2.5, 5.0, 2.5]])
    assert boxes.dtype == np.float64


def test_expansion_one_is_tight_box():
    keypoints = np.array([[[1.0, 2.0], [3.0, 7.0]]])
    np.testing.assert_array_equal(box_from_keypoints(keypoints, 1.0), [[1.0, 2.0, 3.0, 7.0]])


def test_no_persons():
    assert box_from_keypoints(np.zeros((0, 26, 2)), 1.25).shape == (0, 4)


def test_matches_rtmlib_pose_to_bbox_bit_for_bit():
    from rtmlib.tools.solution.pose_tracker import pose_to_bbox

    rng = np.random.default_rng(0)
    keypoints = rng.uniform(-100, 2000, size=(5, 26, 2))
    expected = np.stack([pose_to_bbox(k, 1.25) for k in keypoints])
    np.testing.assert_array_equal(box_from_keypoints(keypoints, 1.25), expected)
