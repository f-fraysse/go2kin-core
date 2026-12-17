import numpy as np

from go2kin_core.methods.ik_methods import (
    keypoint_errors,
    model_match_cost,
    near_limit,
    pair_distance_medians,
    runs_of_frames,
    segment_pose_to_world,
    solved_frames,
)
from go2kin_core.methods.ik_scale_methods import world_to_opensim

HEAD = [0, 1]                       # two head keypoints, never IK keypoints
IK = [2, 3, 4, 5]                   # the IK keypoints of these tests


def test_a_frame_with_one_ik_keypoint_missing_is_not_solved_and_cuts_a_run_in_two():
    state = np.ones((10, 6), np.uint8)
    state[4, 3] = 0                                     # one IK keypoint missing on frame 4
    state[:, IK[0]] = 2                                 # interpolated counts as a value
    solved = solved_frames(state, IK)
    assert solved.tolist() == [True] * 4 + [False] + [True] * 5
    assert runs_of_frames(solved).tolist() == [[0, 3], [5, 9]]


def test_head_keypoints_never_matter():
    state = np.ones((5, 6), np.uint8)
    state[:, HEAD] = 0
    assert solved_frames(state, IK).all()
    measured = np.random.default_rng(0).normal(size=(5, 6, 3))
    model = measured + 0.01
    model[:, HEAD] = np.nan                             # keypoints without a task: no place on the model
    fit, distance = keypoint_errors(measured, model)
    assert np.all(np.isnan(distance[:, HEAD]))
    np.testing.assert_allclose(fit, np.sqrt(3) * 0.01)


def test_runs_of_frames_edges_and_none():
    assert runs_of_frames(np.zeros(4, bool)).shape == (0, 2)
    assert runs_of_frames(np.ones(3, bool)).tolist() == [[0, 2]]
    assert runs_of_frames(np.array([1, 0, 0, 1], bool)).tolist() == [[0, 0], [3, 3]]
    assert runs_of_frames(np.ones(3, bool)).dtype == np.int64


def test_fit_error_of_known_offsets():
    measured = np.zeros((2, 3, 3))
    model = np.zeros((2, 3, 3))
    model[0, :, 0] = [0.03, 0.04, 0.0]                  # distances 3, 4, 0 cm
    model[1, :, 2] = [0.01, 0.01, 0.01]
    fit, distance = keypoint_errors(measured, model)
    np.testing.assert_allclose(distance[0], [0.03, 0.04, 0.0])
    np.testing.assert_allclose(fit, [np.sqrt((0.03 ** 2 + 0.04 ** 2) / 3), 0.01])
    assert fit.dtype == np.float64 and distance.dtype == np.float64


def test_fit_error_is_nan_on_a_frame_with_no_distance():
    fit, _ = keypoint_errors(np.zeros((1, 2, 3)), np.full((1, 2, 3), np.nan))
    assert np.isnan(fit[0])


def test_near_limit_at_both_limits_inside_the_margin_and_nan():
    lower, upper = np.array([-1.0, 0.0]), np.array([1.0, 2.0])
    values = np.array([[-0.95, 1.0], [0.0, 1.95], [0.5, np.nan], [-1.2, 2.5]])
    near = near_limit(values, lower, upper, 0.1)
    assert near.tolist() == [[True, False], [False, True], [False, False], [True, True]]


def test_a_pose_turned_to_the_world_and_back():
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(7, 3, 3)))
    rotation = q * np.sign(np.linalg.det(q))[:, None, None]     # proper rotations
    origin = rng.normal(size=(7, 3))
    pose = segment_pose_to_world(rotation, origin)                 # (7, 4, 4)
    assert pose.dtype == np.float64
    np.testing.assert_array_equal(pose[:, 3], np.tile([0.0, 0.0, 0.0, 1.0], (7, 1)))
    back_rotation = np.swapaxes(world_to_opensim(np.swapaxes(pose[:, :3, :3], -1, -2)), -1, -2)
    np.testing.assert_array_equal(back_rotation, rotation)
    np.testing.assert_array_equal(world_to_opensim(pose[:, :3, 3]), origin)


def test_a_body_in_ground_identity_is_a_quarter_turn_about_world_x():
    # OpenSim's ground X, Y, Z are the world's X, Z, -Y: a body aligned with ground has its Y axis along world Z.
    pose = segment_pose_to_world(np.eye(3), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(pose[:3, :3], [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    np.testing.assert_array_equal(pose[:3, 3], [1.0, -3.0, 2.0])
    point_in_body = np.array([0.0, 1.0, 0.0, 1.0])
    np.testing.assert_array_equal(pose @ point_in_body, [1.0, -3.0, 3.0, 1.0])


def test_pair_distance_medians_and_the_match_cost():
    distances = np.array([[0.40, np.nan, np.nan], [0.42, 0.30, np.nan], [0.50, 0.32, np.nan]])
    medians = pair_distance_medians(distances)
    np.testing.assert_allclose(medians[:2], [0.42, 0.31])
    assert np.isnan(medians[2])
    cost = model_match_cost(medians, np.array([0.45, 0.31, 0.2]))      # third pair: no frame, left out
    np.testing.assert_allclose(cost, np.sqrt((0.03 ** 2 + 0.0) / 2))
    assert np.isnan(model_match_cost(medians, np.array([np.nan, np.nan, 0.2])))
