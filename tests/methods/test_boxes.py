import numpy as np

from go2kin_core.methods.boxes import box_from_keypoints, clip_boxes_to_image, propagated_boxes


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


def test_nan_keypoints_are_left_out():
    keypoints = np.array([[[10.0, 20.0], [np.nan, np.nan], [30.0, 60.0]],
                          [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]]])
    boxes = box_from_keypoints(keypoints, 1.0)
    np.testing.assert_array_equal(boxes[0], [10.0, 20.0, 30.0, 60.0])
    assert np.all(np.isnan(boxes[1]))


# --- clip_boxes_to_image ----------------------------------------------------------------------

def test_clip_boxes_to_image():
    boxes = np.array([[-5.0, -1.0, 50.0, 20.0], [10.0, 5.0, 130.0, 90.0], [np.nan] * 4])
    clipped = clip_boxes_to_image(boxes, (100, 80))
    np.testing.assert_array_equal(clipped[:2], [[0.0, 0.0, 50.0, 20.0], [10.0, 5.0, 100.0, 80.0]])
    assert np.all(np.isnan(clipped[2]))
    assert boxes[0, 0] == -5.0                                    # input untouched


# --- propagated_boxes: the rule for boxes rebuilt between detector frames --------------------

IMAGE = (1000, 800)       # W, H, pixels


def test_propagated_box_hand_values():
    # three keypoints scoring >= 0.3: x 100..300, y 200..600 -> enlarged 1.25x about (200, 400)
    keypoints = np.array([[[100.0, 200.0], [300.0, 600.0], [200.0, 400.0]]])
    scores = np.array([[0.9, 0.3, 0.5]])                          # exactly 0.3 is kept
    boxes, has_box = propagated_boxes(keypoints, scores, 0.3, 1.25, IMAGE)
    np.testing.assert_array_equal(boxes, [[75.0, 150.0, 325.0, 650.0]])
    np.testing.assert_array_equal(has_box, [True])
    assert boxes.dtype == np.float64


def test_low_score_and_score_zero_keypoints_do_not_enlarge_the_box():
    # the property rtmlib's pose_to_bbox lacks: a keypoint far outside the image scoring 0.2, and a
    # score-0 keypoint at an invented location, both left out
    inner = [[400.0, 300.0], [600.0, 500.0]]
    keypoints = np.array([inner + [[5000.0, -3000.0], [-90.0, -90.0]]])
    scores = np.array([[0.8, 0.8, 0.2, 0.0]])
    boxes, has_box = propagated_boxes(keypoints, scores, 0.3, 1.25, IMAGE)
    np.testing.assert_array_equal(boxes, box_from_keypoints(np.array([inner]), 1.25))
    assert has_box[0]
    assert not np.array_equal(box_from_keypoints(keypoints, 1.25), boxes)   # all keypoints: another box


def test_all_keypoints_scoring_high_inside_the_image_give_box_from_keypoints():
    rng = np.random.default_rng(1)
    keypoints = rng.uniform(300, 600, size=(4, 26, 2))
    boxes, has_box = propagated_boxes(keypoints, np.full((4, 26), 0.9), 0.3, 1.25, IMAGE)
    np.testing.assert_array_equal(boxes, box_from_keypoints(keypoints, 1.25))
    assert has_box.all()


def test_box_at_the_edge_is_clipped_not_dropped():
    keypoints = np.array([[[900.0, 700.0], [990.0, 790.0]]])     # enlarged: 888.75..1001.25, 688.75..801.25
    boxes, has_box = propagated_boxes(keypoints, np.ones((1, 2)), 0.3, 1.25, IMAGE)
    np.testing.assert_array_equal(boxes, [[888.75, 688.75, 1000.0, 800.0]])
    assert has_box[0]


def test_poses_with_no_box():
    keypoints = np.array([
        [[100.0, 100.0], [200.0, 200.0]],        # 0: no keypoint kept
        [[100.0, 100.0], [200.0, 200.0]],        # 1: one keypoint kept: no width, no height
        [[1100.0, 100.0], [1300.0, 300.0]],      # 2: wholly right of the image: clipped to no width
        [[100.0, -400.0], [200.0, -100.0]],      # 3: wholly above the image: clipped to no height
        [[100.0, 100.0], [200.0, 200.0]],        # 4: a box
    ])
    scores = np.array([[0.1, 0.29], [0.9, 0.1], [0.9, 0.9], [0.9, 0.9], [0.9, 0.9]])
    boxes, has_box = propagated_boxes(keypoints, scores, 0.3, 1.25, IMAGE)
    np.testing.assert_array_equal(has_box, [False, False, False, False, True])
    assert np.all(np.isnan(boxes[0]))


def test_no_poses():
    boxes, has_box = propagated_boxes(np.zeros((0, 26, 2)), np.zeros((0, 26)), 0.3, 1.25, IMAGE)
    assert boxes.shape == (0, 4) and has_box.shape == (0,)
