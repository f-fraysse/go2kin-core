"""Tests of the ids methods on a synthetic scene with known answers.

Scene: four cameras on a square looking at the centre, with mild distortion
(synthetic_cameras); people as sets of 3D joints, projected through the forward camera model
(project_points then distort_points), with scores.
"""

import numpy as np
import pytest

from go2kin_core.methods.boxes import box_from_keypoints
from go2kin_core.methods.camera import undistort_points
from go2kin_core.methods.dlt import point_depths, project_points, reprojection_errors, triangulate_linear
from go2kin_core.methods.ids_methods import (
    assign_camera_pair,
    assign_one_to_one,
    associate_frame,
    duplicate_distances,
    group_pairs,
    mark_duplicates,
    order_tracks,
    pair_costs,
    person_joints,
    persons_from_groups,
    pose_distances,
    remove_short_tracks,
    resolve_conflicts,
    track_persons,
    track_statistics,
)
from tests.methods.synthetic_cameras import FOCAL_PX, square_cameras, world_to_pixels

# Thresholds used throughout (the values of sessions 4a to 4c, here only as test inputs).
JOINT_SCORE = 0.1
MIN_SHARED = 3
PAIR_THRESHOLD_RAD = 15.0 / FOCAL_PX        # 15 px at f = 1400 px
MIN_CAMERAS = 2
DUP_SCORE = 0.1
DUP_THRESHOLD = 0.15
FPS = 50.0
MEMORY_S = 0.5
TRACK_DISTANCE_M = 0.5

# A standing person facing +x, feet at the origin, metres: head, neck, then the 12 association
# joints (shoulders, elbows, wrists, hips, knees, ankles; left then right).
BODY = np.array([
    [0.0, 0.0, 1.70], [0.0, 0.0, 1.50],
    [0.0, 0.20, 1.45], [0.0, -0.20, 1.45], [0.05, 0.25, 1.15], [0.05, -0.25, 1.15],
    [0.15, 0.25, 0.90], [0.15, -0.25, 0.90], [0.0, 0.12, 0.95], [0.0, -0.12, 0.95],
    [0.05, 0.12, 0.50], [0.05, -0.12, 0.50], [0.0, 0.12, 0.08], [0.0, -0.12, 0.08],
])
K_KEYPOINTS = len(BODY)
ASSOCIATION_JOINTS = np.arange(2, 14)


def person(x, y, yaw_deg=0.0):
    """3D joints (K, 3) of a person standing at (x, y) on the floor, turned by yaw about z."""
    a = np.deg2rad(yaw_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    return BODY @ Rz.T + np.array([x, y, 0.0])


def scene(scale=1.0):
    """The four cameras; scale multiplies K (the same scene rendered at scale x the resolution).

    returns K (4, 3, 3), distortions (4, 5), P (4, 3, 4) = [R | t]
    """
    K, dist, _, _, P = square_cameras()
    K = K * np.array([scale, scale, 1.0])[None, :, None]
    return K, dist, P


def render(people, K, dist, P, seen_by=None, noise_px=0.0, seed=0, scale=1.0):
    """Detections of one frame: detection slot d in each camera is person d, if seen.

    people  : (N, K, 3) metres; seen_by : list of N lists of camera indices (default: all)
    noise_px: Gaussian noise, pixels at scale 1 (multiplied by scale)
    returns pixels (C, N, K, 2), points (C, N, K, 2) normalised, scores (C, N, K), available (C, N)
    """
    people = np.asarray(people, dtype=float)
    C, N = len(P), len(people)
    pixels = world_to_pixels(people, K, dist, P)                                    # (C, N, K, 2)
    width, height = 1920 * scale, 1080 * scale
    assert np.all((pixels[..., 0] > 0) & (pixels[..., 0] < width) & (pixels[..., 1] > 0) & (pixels[..., 1] < height))
    pixels = pixels + np.random.default_rng(seed).normal(0.0, noise_px * scale, pixels.shape)
    available = np.ones((C, N), dtype=bool)
    if seen_by is not None:
        available[:] = False
        for n, cameras in enumerate(seen_by):
            available[cameras, n] = True
    pixels[~available] = np.nan
    scores = np.where(available[..., None], 0.9, 0.0) * np.ones((C, N, K_KEYPOINTS))
    points = np.stack([undistort_points(pixels[c], K[c], dist[c], "brown_conrady") for c in range(C)])
    return pixels, points, scores, available


def associate(points, scores, available, P, threshold=PAIR_THRESHOLD_RAD):
    return associate_frame(points, scores, available, P, ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED,
                           threshold, MIN_CAMERAS)


def as_groups(person_detections):
    """Set of frozensets of (camera, detection) per person row."""
    return {frozenset((c, int(d)) for c, d in enumerate(row) if d >= 0) for row in person_detections}


# ---------------------------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------------------------

def one_camera(pixels_list, scores_list):
    """keypoints (D, K, 2), scores (D, K), boxes (D, 4) of one camera."""
    keypoints, scores = np.array(pixels_list), np.array(scores_list)
    return keypoints, scores, box_from_keypoints(keypoints, 1.25)


def test_duplicate_distance_hand_value():
    keypoints = np.array([[[0.0, 0.0], [10.0, 0.0]], [[3.0, 4.0], [13.0, 4.0]]])     # 5 px apart
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 20.0, 20.0]])                # areas 100, 400
    d = duplicate_distances(keypoints, np.full((2, 2), 0.9), boxes, DUP_SCORE)
    assert d[0, 1] == d[1, 0] == pytest.approx(5.0 / 20.0)
    assert np.all(np.isnan(np.diag(d)))


def test_second_box_on_same_person_is_marked():
    K, dist, P = scene()
    pixels = world_to_pixels(person(0.0, 0.0)[None], K, dist, P)[0, 0]               # (K, 2) camera 0
    other = pixels.copy()
    other_scores = np.full(K_KEYPOINTS, 0.9)
    other[[0, 1, 12, 13]] += 300.0                                                   # low-score keypoints far off
    other_scores[[0, 1, 12, 13]] = 0.05
    keypoints, scores, boxes = one_camera([pixels, other], [np.full(K_KEYPOINTS, 0.9), other_scores])
    distances = duplicate_distances(keypoints, scores, boxes, DUP_SCORE)
    assert distances[0, 1] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_array_equal(mark_duplicates(distances, scores, DUP_THRESHOLD), [-1, 0])


def test_two_people_standing_close_are_not_duplicates():
    K, dist, P = scene()
    pixels = world_to_pixels(np.stack([person(0.0, 0.0), person(0.0, 0.3)]), K, dist, P)[0]
    keypoints, scores, boxes = one_camera(pixels, np.full((2, K_KEYPOINTS), 0.9))
    distances = duplicate_distances(keypoints, scores, boxes, DUP_SCORE)
    assert distances[0, 1] > DUP_THRESHOLD
    np.testing.assert_array_equal(mark_duplicates(distances, scores, DUP_THRESHOLD), [-1, -1])


def test_detections_sharing_no_confident_keypoint_are_not_duplicates():
    K, dist, P = scene()
    pixels = world_to_pixels(person(0.0, 0.0)[None], K, dist, P)[0, 0]
    first, second = np.full(K_KEYPOINTS, 0.9), np.full(K_KEYPOINTS, 0.9)
    first[7:] = 0.05
    second[:7] = 0.05
    keypoints, scores, boxes = one_camera([pixels, pixels], [first, second])
    distances = duplicate_distances(keypoints, scores, boxes, DUP_SCORE)
    assert np.isnan(distances[0, 1])
    np.testing.assert_array_equal(mark_duplicates(distances, scores, DUP_THRESHOLD), [-1, -1])


def test_three_detections_of_one_person_point_to_the_highest_scoring():
    K, dist, P = scene()
    pixels = world_to_pixels(person(0.0, 0.0)[None], K, dist, P)[0, 0]
    keypoints, scores, boxes = one_camera(
        [pixels + 2.0, pixels - 3.0, pixels],
        [np.full(K_KEYPOINTS, 0.6), np.full(K_KEYPOINTS, 0.7), np.full(K_KEYPOINTS, 0.9)])
    distances = duplicate_distances(keypoints, scores, boxes, DUP_SCORE)
    np.testing.assert_array_equal(mark_duplicates(distances, scores, DUP_THRESHOLD), [2, 2, -1])


def test_duplicate_points_to_the_nearest_kept_detection():
    # 0 and 1 are both kept (0.3 apart); 2 is within the threshold of both, nearer to 1.
    distances = np.array([[np.nan, 0.3, 0.12], [0.3, np.nan, 0.05], [0.12, 0.05, np.nan]])
    scores = np.array([[0.9], [0.8], [0.7]])
    np.testing.assert_array_equal(mark_duplicates(distances, scores, DUP_THRESHOLD), [-1, -1, 1])


# ---------------------------------------------------------------------------------------------
# Association
# ---------------------------------------------------------------------------------------------

def test_assign_one_to_one_forbids_nan_and_keeps_most_matches():
    costs = np.array([[0.1, 0.2], [np.nan, 0.15]])
    rows, cols = assign_one_to_one(costs)                  # 0-0 + 1-1 (0.25) beats 0-1 alone
    assert sorted(zip(rows.tolist(), cols.tolist())) == [(0, 0), (1, 1)]
    rows, cols = assign_one_to_one(np.array([[np.nan, 1.0, np.nan]]))
    assert (rows.tolist(), cols.tolist()) == ([0], [1])
    rows, cols = assign_one_to_one(np.full((2, 3), np.nan))
    assert len(rows) == len(cols) == 0


def test_threshold_comes_before_the_assignment():
    # The case of the 4d report: rows A, B; columns a, b. Assigning first would take A-b and B-a
    # (two matches), then drop A-b; forbidding A-b first leaves A-a, the correct pair.
    costs = np.array([[0.001, 0.5], [0.002, np.nan]])
    assert 0.5 > PAIR_THRESHOLD_RAD
    rows, cols = assign_one_to_one(costs)                      # the old order's assignment
    assert sorted(zip(rows.tolist(), cols.tolist())) == [(0, 1), (1, 0)]
    rows, cols = assign_camera_pair(costs, PAIR_THRESHOLD_RAD)
    assert (rows.tolist(), cols.tolist()) == ([0], [0])        # A-a; B unpaired


def test_cost_equal_to_the_threshold_is_accepted():
    rows, cols = assign_camera_pair(np.array([[0.01, 0.0100001]]), 0.01)
    assert (rows.tolist(), cols.tolist()) == ([0], [0])
    rows, cols = assign_camera_pair(np.array([[0.0100001]]), 0.01)
    assert len(rows) == 0


def test_group_pairs_connected_components():
    pair_cameras = np.array([[0, 1], [1, 2], [0, 3]])
    pair_detections = np.array([[1, 0], [0, 2], [0, 1]])
    group_of = group_pairs(pair_cameras, pair_detections, 4, 3)
    expected = np.full((4, 3), -1)
    expected[0, 0], expected[3, 1] = 0, 0                  # lowest node (0, 0) -> group 0
    expected[0, 1], expected[1, 0], expected[2, 2] = 1, 1, 1
    np.testing.assert_array_equal(group_of, expected)


def test_one_person_in_four_cameras():
    K, dist, P = scene()
    _, points, scores, available = render([person(0.2, -0.1, 30)], K, dist, P)
    detections, n_pairs, mean_cost, n_conflicts, n_behind = associate(points, scores, available, P)
    np.testing.assert_array_equal(detections, [[0, 0, 0, 0]])
    assert n_pairs.tolist() == [6]
    assert mean_cost[0] == pytest.approx(0.0, abs=1e-9)
    assert n_conflicts == 0 and n_behind == 0


def test_two_people_give_two_groups():
    K, dist, P = scene()
    _, points, scores, available = render([person(-0.6, 0.3, 10), person(0.7, -0.4, 200)], K, dist, P)
    # the second camera lists the two people the other way round
    points[1], scores[1] = points[1, ::-1].copy(), scores[1, ::-1].copy()
    detections, n_pairs, _, n_conflicts, _ = associate(points, scores, available, P)
    assert as_groups(detections) == {frozenset({(0, 0), (1, 1), (2, 0), (3, 0)}),
                                     frozenset({(0, 1), (1, 0), (2, 1), (3, 1)})}
    assert n_pairs.tolist() == [6, 6] and n_conflicts == 0


def test_person_seen_by_two_cameras_only_is_a_person():
    K, dist, P = scene()
    _, points, scores, available = render([person(0.0, 0.0), person(0.8, 0.5)], K, dist, P,
                                          seen_by=[[0, 1, 2, 3], [1, 3]])
    detections, n_pairs, _, _, _ = associate(points, scores, available, P)
    assert as_groups(detections) == {frozenset({(0, 0), (1, 0), (2, 0), (3, 0)}), frozenset({(1, 1), (3, 1)})}
    assert sorted(n_pairs.tolist()) == [1, 6]


def test_detection_in_one_camera_only_is_unassigned():
    K, dist, P = scene()
    _, points, scores, available = render([person(0.0, 0.0), person(0.8, 0.5)], K, dist, P,
                                          seen_by=[[0, 1, 2, 3], [2]])
    detections, _, _, _, _ = associate(points, scores, available, P)
    np.testing.assert_array_equal(detections, [[0, 0, 0, 0]])


def test_noise_below_threshold_associates_and_well_above_does_not():
    K, dist, P = scene()
    _, points, scores, available = render([person(0.1, 0.2, 45)], K, dist, P, noise_px=1.0, seed=1)
    detections, n_pairs, mean_cost, _, _ = associate(points, scores, available, P)
    np.testing.assert_array_equal(detections, [[0, 0, 0, 0]])
    assert n_pairs.tolist() == [6]
    assert 0.0 < mean_cost[0] < PAIR_THRESHOLD_RAD / 5
    _, points, scores, available = render([person(0.1, 0.2, 45)], K, dist, P, noise_px=80.0, seed=1)
    detections, _, _, _, _ = associate(points, scores, available, P)
    assert detections.shape == (0, 4)


def test_twice_the_resolution_gives_the_same_costs_and_groups():
    people = [person(-0.5, 0.2, 20), person(0.6, -0.3, 160)]
    results = []
    for scale in (1.0, 2.0):
        K, dist, P = scene(scale)
        pixels, points, scores, available = render(people, K, dist, P, noise_px=2.0, seed=3, scale=scale)
        costs, behind_costs = pair_costs(points[0], scores[0], points[2], scores[2], P[0], P[2],
                                         ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
        # cameras 0 and 2 face each other: the two mismatched pairs triangulate behind one of them
        assert np.array_equal(np.isnan(costs), ~np.eye(2, dtype=bool))
        costs = np.where(np.isnan(costs), behind_costs, costs)                     # every pair's cost
        results.append((pixels, costs, associate(points, scores, available, P)))
    (pixels1, costs1, out1), (pixels2, costs2, out2) = results
    np.testing.assert_allclose(pixels2, 2.0 * pixels1, rtol=1e-12)
    np.testing.assert_allclose(costs2, costs1, rtol=1e-6, atol=1e-12)
    assert np.all(costs1 > 0)
    np.testing.assert_array_equal(out2[0], out1[0])
    np.testing.assert_allclose(out2[2], out1[2], rtol=1e-6)


def test_joint_below_score_in_one_view_is_left_out_of_the_pair_cost():
    K, dist, P = scene()
    pixels, _, scores, _ = render([person(0.0, 0.0)], K, dist, P)
    pixels[1, 0, 6] += 200.0                                   # a wrong left wrist in camera 1
    points = np.stack([undistort_points(pixels[c], K[c], dist[c], "brown_conrady") for c in range(4)])
    args = (P[0], P[1], ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
    assert pair_costs(points[0], scores[0], points[1], scores[1], *args)[0][0, 0] > PAIR_THRESHOLD_RAD / 10
    scores[1, 0, 6] = 0.05                                     # now below joint_score: left out
    assert pair_costs(points[0], scores[0], points[1], scores[1], *args)[0][0, 0] == pytest.approx(0.0, abs=1e-9)


def test_fewer_than_min_shared_joints_gives_no_pair():
    K, dist, P = scene()
    _, points, scores, _ = render([person(0.0, 0.0)], K, dist, P)
    args = (P[0], P[1], ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
    scores[1, 0, ASSOCIATION_JOINTS[3:]] = 0.0                 # 3 shared joints: a pair
    assert np.isfinite(pair_costs(points[0], scores[0], points[1], scores[1], *args)[0][0, 0])
    scores[1, 0, ASSOCIATION_JOINTS[2]] = 0.0                  # 2 shared joints: no pair
    assert np.isnan(pair_costs(points[0], scores[0], points[1], scores[1], *args)[0][0, 0])


# ---------------------------------------------------------------------------------------------
# Cheirality: a pair must triangulate in front of both cameras
# ---------------------------------------------------------------------------------------------

# Bodies behind cameras 0 and 1 (on the far side of y > 0), and behind cameras 2 and 3 (y < 0).
# Their exact normalised projections (project_points does not check depth) are what each camera
# would see along the line through its centre: rays that cross behind the cameras.
BEHIND_01 = person(0.5, 9.0, 20)
BEHIND_23 = person(-0.5, -9.0, 70)


def exact_frame(bodies, seen_by, P):
    """Exact normalised points of one frame, no distortion: slot n holds body n in the cameras
    of seen_by[n]. returns points (C, N, K, 2), scores (C, N, K), available (C, N)."""
    C, N = len(P), len(bodies)
    points = np.full((C, N, K_KEYPOINTS, 2), np.nan)
    available = np.zeros((C, N), bool)
    for n, (body, cameras) in enumerate(zip(bodies, seen_by)):
        for c in cameras:
            points[c, n], available[c, n] = project_points(body, P[c]), True
    return points, np.where(available[..., None], 0.9, 0.0) * np.ones((C, N, K_KEYPOINTS)), available


def test_pair_crossing_behind_the_cameras_is_refused():
    _, _, P = scene()
    assert np.all(point_depths(BEHIND_01, P[:2]) < 0)
    points, scores, _ = exact_frame([BEHIND_01], [[0, 1]], P)
    views = points[:2, 0, ASSOCIATION_JOINTS].transpose(1, 0, 2)                   # (J, 2 views, 2)
    X = triangulate_linear(views, np.ones((len(ASSOCIATION_JOINTS), 2)), P[:2])
    assert np.max(reprojection_errors(X, views, np.ones((len(ASSOCIATION_JOINTS), 2)), P[:2])) < 1e-12
    costs, behind_costs = pair_costs(points[0], scores[0], points[1], scores[1], P[0], P[1],
                                     ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
    assert np.isnan(costs[0, 0])
    assert behind_costs[0, 0] == pytest.approx(0.0, abs=1e-12)


def test_pair_in_front_of_the_cameras_is_unaffected():
    K, dist, P = scene()
    _, points, scores, _ = render([person(0.1, 0.2, 45)], K, dist, P, noise_px=1.0, seed=2)
    costs, behind_costs = pair_costs(points[0], scores[0], points[1], scores[1], P[0], P[1],
                                     ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
    views = points[:2, 0, ASSOCIATION_JOINTS].transpose(1, 0, 2)                   # (J, 2 views, 2)
    w = np.ones((len(ASSOCIATION_JOINTS), 2))
    expected = reprojection_errors(triangulate_linear(views, w, P[:2]), views, w, P[:2]).mean()
    assert costs[0, 0] == pytest.approx(expected, rel=1e-12) and costs[0, 0] > 0
    assert np.all(np.isnan(behind_costs))


def test_only_behind_pairs_under_the_threshold_are_counted():
    # Two pairs behind the cameras: cameras 0-1 exact (cost ~0, under the threshold), cameras
    # 2-3 with camera 3's view shifted (cost above the threshold). Only the first is counted.
    _, _, P = scene()
    points, scores, available = exact_frame([BEHIND_01, BEHIND_23], [[0, 1], [2, 3]], P)
    points[3, 1] += np.array([0.1, 0.1])
    assert np.all(point_depths(BEHIND_23, P[2:]) < 0)
    for i in range(4):
        for j in range(i + 1, 4):
            di, dj = np.nonzero(available[i])[0], np.nonzero(available[j])[0]
            costs, behind_costs = pair_costs(points[i, di], scores[i, di], points[j, dj], scores[j, dj],
                                             P[i], P[j], ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
            if (i, j) == (0, 1):
                assert np.isnan(costs[0, 0]) and behind_costs[0, 0] <= PAIR_THRESHOLD_RAD
            elif (i, j) == (2, 3):
                assert np.isnan(costs[0, 0]) and behind_costs[0, 0] > PAIR_THRESHOLD_RAD
            else:                                              # mismatched bodies: never under the threshold
                assert not np.any(costs <= PAIR_THRESHOLD_RAD) and not np.any(behind_costs <= PAIR_THRESHOLD_RAD)
    detections, _, _, _, n_behind = associate(points, scores, available, P)
    assert detections.shape == (0, 4)
    assert n_behind == 1


# ---------------------------------------------------------------------------------------------
# Same-camera conflicts
# ---------------------------------------------------------------------------------------------

def test_conflict_keeps_the_lower_mean_cost_and_drops_a_camera_linked_through_the_other():
    # Camera 1 holds detections 0 and 1, both in one group. Detection 1 is camera 3's only link.
    pair_cameras = np.array([[0, 1], [0, 2], [1, 2], [1, 3]])
    pair_detections = np.array([[0, 0], [0, 0], [1, 0], [1, 0]])
    costs = np.array([0.001, 0.001, 0.005, 0.004])             # means: (1, 0) 0.001, (1, 1) 0.0045
    group_of = group_pairs(pair_cameras, pair_detections, 4, 2)
    assert np.sum(group_of == 0) == 5                          # one group of five detections
    group_of, pair_kept, n_conflicts = resolve_conflicts(group_of, pair_cameras, pair_detections, costs)
    assert n_conflicts == 1
    assert pair_kept.tolist() == [True, True, False, False]
    assert group_of[1, 1] == -1 and group_of[3, 0] == -1       # removed, and left without a link
    detections, n_pairs, mean_cost = persons_from_groups(
        group_of, pair_cameras[pair_kept], pair_detections[pair_kept], costs[pair_kept], MIN_CAMERAS)
    np.testing.assert_array_equal(detections, [[0, 0, 0, -1]])
    assert n_pairs.tolist() == [2]
    assert mean_cost[0] == pytest.approx(0.001)


def test_one_conflict_per_camera_and_group():
    # Cameras 0 and 2 each hold two detections of one group: two conflicts.
    # One pair per camera pair; camera 1's and camera 3's detection 0 link everything.
    pair_cameras = np.array([[0, 1], [1, 2], [0, 3], [2, 3], [1, 3]])
    pair_detections = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [0, 0]])
    costs = np.array([0.001, 0.002, 0.003, 0.004, 0.002])
    group_of = group_pairs(pair_cameras, pair_detections, 4, 2)
    assert np.sum(group_of == 0) == 6
    group_of, pair_kept, n_conflicts = resolve_conflicts(group_of, pair_cameras, pair_detections, costs)
    assert n_conflicts == 2
    # camera 0 keeps detection 0 (0.001 < 0.003), camera 2 keeps detection 0 (0.002 < 0.004)
    assert pair_kept.tolist() == [True, True, False, False, True]
    np.testing.assert_array_equal(group_of, [[0, -1], [0, -1], [0, -1], [0, -1]])


def test_persons_from_groups_refuses_an_unresolved_group():
    group_of = np.array([[0, 0], [0, -1]])
    with pytest.raises(ValueError, match="resolve_conflicts first"):
        persons_from_groups(group_of, np.array([[0, 1], [0, 1]]), np.array([[0, 0], [1, 0]]),
                            np.array([0.1, 0.1]), MIN_CAMERAS)


def test_empty_frame():
    _, _, P = scene()
    out = associate(np.zeros((4, 0, K_KEYPOINTS, 2)), np.zeros((4, 0, K_KEYPOINTS)), np.zeros((4, 0), bool), P)
    assert out[0].shape == (0, 4) and out[1].shape == (0,) and out[3] == 0 and out[4] == 0


# ---------------------------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------------------------

def test_person_joints_recovers_the_3d_joints():
    K, dist, P = scene()
    truth = np.stack([person(0.3, -0.2, 70), person(-0.7, 0.6, 250)])
    _, points, scores, _ = render(truth, K, dist, P)
    detections = np.array([[0, 0, 0, 0], [1, -1, 1, -1]])      # person 1 in cameras 0 and 2 only
    scores[0, 0, ASSOCIATION_JOINTS[0]] = 0.05                 # one joint below the score in camera 0
    scores[2, 1, ASSOCIATION_JOINTS[1]] = 0.05                 # person 1: that joint left with 1 camera
    joints = person_joints(points, scores, detections, P, ASSOCIATION_JOINTS, JOINT_SCORE)
    assert joints.shape == (2, 12, 3)
    np.testing.assert_allclose(joints[0], truth[0, ASSOCIATION_JOINTS], atol=1e-7)
    assert np.all(np.isnan(joints[1, 1]))
    keep = np.arange(12) != 1
    np.testing.assert_allclose(joints[1, keep], truth[1, ASSOCIATION_JOINTS][keep], atol=1e-7)


def test_person_joint_behind_a_camera_is_missing():
    _, _, P = scene()
    truth = person(0.3, -0.2, 70)
    moved = truth.copy()
    moved[ASSOCIATION_JOINTS[4]] = BEHIND_01[ASSOCIATION_JOINTS[4]]            # one joint behind cameras 0 and 1
    points, scores, _ = exact_frame([moved], [[0, 1]], P)
    joints = person_joints(points, scores, np.array([[0, 0, -1, -1]]), P, ASSOCIATION_JOINTS, JOINT_SCORE)
    assert np.all(np.isnan(joints[0, 4]))
    keep = np.arange(12) != 4
    np.testing.assert_allclose(joints[0, keep], truth[ASSOCIATION_JOINTS][keep], atol=1e-7)


def test_pose_distances():
    a = BODY[ASSOCIATION_JOINTS][None]
    b = np.stack([a[0] + [0.1, 0.0, 0.0], a[0] + [0.0, 0.0, 2.0]])
    np.testing.assert_allclose(pose_distances(a, b, MIN_SHARED), [[0.1, 2.0]])
    sparse = b.copy()
    sparse[0, 3:] = np.nan                                     # 3 joints present: a distance
    sparse[1, 2:] = np.nan                                     # 2 joints: none
    d = pose_distances(a, sparse, MIN_SHARED)
    assert d[0, 0] == pytest.approx(0.1) and np.isnan(d[0, 1])


def walk(start, velocity, n_frames, fps=FPS):
    """Association joints (n_frames, 12, 3) of a person walking at constant velocity (m/s)."""
    t = np.arange(n_frames)[:, None] / fps
    positions = np.asarray(start) + t * np.asarray(velocity)                       # (S, 2)
    return np.stack([person(x, y)[ASSOCIATION_JOINTS] for x, y in positions])


def track(joints, present):
    return track_persons(joints, present, FPS, MEMORY_S, TRACK_DISTANCE_M, MIN_SHARED)


def shuffled(people, seed=0):
    """Stack people (N, S, 12, 3) into rows shuffled per frame; returns joints, present, identity (S, N)."""
    people = np.asarray(people)
    N, S = people.shape[:2]
    rng = np.random.default_rng(seed)
    identity = np.stack([rng.permutation(N) for _ in range(S)])                    # (S, N): row -> person
    joints = people[identity, np.arange(S)[:, None]]                               # (S, N, 12, 3)
    return joints, np.ones((S, N), bool), identity


def tracks_of_each_person(track_of, identity):
    """The set of track numbers given to each true person over all frames."""
    return [set(track_of[identity == n].tolist()) for n in range(identity.shape[1])]


def test_two_people_walking_keep_their_tracks():
    joints, present, identity = shuffled([walk((-1.0, -0.5), (1.5, 0.0), 60), walk((1.0, 0.5), (-1.0, 0.3), 60)])
    track_of, _ = track(joints, present)
    assert tracks_of_each_person(track_of, identity) == [{0}, {1}]


def test_two_people_passing_more_than_the_limit_apart_do_not_swap():
    a = walk((-1.0, -0.4), (2.0, 0.0), 50)                     # 0.8 m apart when they pass
    b = walk((1.0, 0.4), (-2.0, 0.0), 50)
    joints, present, identity = shuffled([a, b], seed=5)
    track_of, _ = track(joints, present)
    assert sorted(tracks_of_each_person(track_of, identity), key=min) == [{0}, {1}]


def one_person(joints, seen):
    """Rows for one person: joints (S, 1, 12, 3), present (S, 1)."""
    return joints[:, None], np.asarray(seen)[:, None]


def test_short_absence_keeps_the_track():
    seen = np.ones(40, bool)
    seen[10:20] = False                                        # last seen 9, back at 20: 11 / 50 = 0.22 s
    joints, present = one_person(walk((0.0, 0.0), (0.2, 0.0), 40), seen)
    track_of, _ = track(joints, present)
    assert set(track_of[present].tolist()) == {0}


def test_long_absence_gives_a_new_track():
    seen = np.ones(60, bool)
    seen[10:40] = False                                        # back at 40: 31 / 50 = 0.62 s > 0.5 s
    joints, present = one_person(walk((0.0, 0.0), (0.0, 0.0), 60), seen)
    track_of, _ = track(joints, present)
    assert set(track_of[:10, 0].tolist()) == {0} and set(track_of[40:, 0].tolist()) == {1}


def test_reappearing_further_than_the_limit_gives_a_new_track():
    joints = walk((0.0, 0.0), (0.0, 0.0), 30)
    joints[15:] += np.array([0.8, 0.0, 0.0])                   # jumps 0.8 m > 0.5 m after a short gap
    seen = np.ones(30, bool)
    seen[12:15] = False
    track_of, _ = track(*one_person(joints, seen))
    assert set(track_of[:12, 0].tolist()) == {0} and set(track_of[15:, 0].tolist()) == {1}


def test_per_track_outputs():
    # One person, 0.02 m per frame, absent for frames 5-7 (a gap of 3); after the gap it is
    # 4 steps (0.08 m) from its last seen pose. A second person appears at frame 8 only.
    joints = np.full((12, 2, 12, 3), np.nan)
    present = np.zeros((12, 2), bool)
    first = walk((0.0, 0.0), (0.02 * FPS, 0.0), 12)
    for s in [0, 1, 2, 3, 4, 8, 9, 10, 11]:
        joints[s, 0], present[s, 0] = first[s], True
    joints[8, 1], present[8, 1] = walk((1.5, 1.0), (0.0, 0.0), 1)[0], True
    track_of, match_distance = track(joints, present)
    assert track_of[8].tolist() == [0, 1]
    first_frame, last_frame, frames_seen, gap, largest = track_statistics(track_of, match_distance)
    assert first_frame.tolist() == [0, 8] and last_frame.tolist() == [11, 8]
    assert frames_seen.tolist() == [9, 1] and gap.tolist() == [3, 0]
    assert largest[0] == pytest.approx(0.08) and np.isnan(largest[1])
    assert np.isnan(match_distance[0, 0]) and match_distance[1, 0] == pytest.approx(0.02)


def test_empty_rows_and_persons_without_distance():
    joints = np.full((3, 2, 12, 3), np.nan)                    # a person with no joint cannot be matched
    present = np.array([[True, False], [True, False], [False, False]])
    track_of, match_distance = track(joints, present)
    assert track_of.tolist() == [[0, -1], [1, -1], [-1, -1]]
    assert np.all(np.isnan(match_distance))


# ---------------------------------------------------------------------------------------------
# Short tracks and order
# ---------------------------------------------------------------------------------------------

def test_short_tracks_by_time_seen_not_span():
    track_of = np.full((60, 3), -1)
    track_of[0:5, 0] = 0                                       # 5 frames at 50 fps = 0.1 s: kept
    track_of[10:13, 1] = 1                                     # 3 frames = 0.06 s: removed
    track_of[[0, 20, 39], 2] = 2                               # 3 frames over 40: removed (not the span)
    out, n_removed, n_frames = remove_short_tracks(track_of, FPS, 0.1)
    assert n_removed == 2 and n_frames == 6
    assert set(np.unique(out).tolist()) == {-1, 0}
    np.testing.assert_array_equal(out[:, 0], track_of[:, 0])


def test_order_by_frames_seen_then_first_frame():
    track_of = np.full((20, 3), -1)
    track_of[5:8, 0] = 0                                       # 3 frames, from frame 5
    track_of[0:7, 1] = 1                                       # 7 frames
    track_of[2:5, 2] = 3                                       # 3 frames, from frame 2 (number 2 unused)
    out, old_track = order_tracks(track_of)
    assert old_track.tolist() == [1, 3, 0]
    assert set(out[0:7, 1].tolist()) == {0} and set(out[2:5, 2].tolist()) == {1} and set(out[5:8, 0].tolist()) == {2}
    assert np.all(out[track_of < 0] == -1)


def test_no_tracks():
    track_of = np.full((4, 2), -1)
    out, old_track = order_tracks(track_of)
    assert np.all(out == -1) and len(old_track) == 0
    out, n_removed, n_frames = remove_short_tracks(track_of, FPS, 0.1)
    assert np.all(out == -1) and n_removed == n_frames == 0
    first_frame, *_ = track_statistics(track_of, np.full((4, 2), np.nan))
    assert len(first_frame) == 0
