"""Tests of the ids methods on a synthetic scene with known answers.

Scene: four cameras on a square looking at the centre, with mild distortion
(synthetic_cameras); people as sets of 3D joints, projected through the forward camera model
(project_points then distort_points), with scores.
"""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from go2kin_core.methods.boxes import box_from_keypoints
from go2kin_core.methods.camera import undistort_points
from go2kin_core.methods.dlt import (
    point_depths,
    project_points,
    ray_distances,
    reprojection_errors,
    triangulate_linear,
)
from go2kin_core.methods.ids_methods import (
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
from tests.methods.synthetic_cameras import FOCAL_PX, look_at, world_to_pixels
from tests.methods.synthetic_scene import ASSOCIATION_JOINTS, BODY, K_KEYPOINTS, person, render, scene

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

def pairs(rows, cols):
    return sorted(zip(rows.tolist(), cols.tolist()))


def test_assign_one_to_one_never_chooses_nan():
    costs = np.array([[0.1, 0.2], [np.nan, 0.15]])
    assert pairs(*assign_one_to_one(costs, 1.0)) == [(0, 0), (1, 1)]    # worth 0.9 + 0.85 > 0.8
    assert pairs(*assign_one_to_one(np.array([[np.nan, 1.0, np.nan]]), 2.0)) == [(0, 1)]
    assert pairs(*assign_one_to_one(np.full((2, 3), np.nan), 1.0)) == []


def test_good_pair_is_not_given_up_for_two_pairs_just_under_the_limit():
    # walk_001 frame 120, cam02 (rows) with cam03 (columns), px at f = 1978 px (session 4f report,
    # section 2). Subject-subject and operator-operator (worth 13.75 + 12.85) beat subject-subject,
    # operator-stand and stand-operator (worth 13.75 + 0.03 + 0.27); the stand is left unpaired.
    costs = np.array([[1.28, 11.29, 23.42],     # subject
                      [14.16, 2.18, 15.00],     # operator
                      [19.91, 14.76, 15.37]])   # stand
    assert pairs(*assign_one_to_one(costs, 15.03)) == [(0, 0), (1, 1)]


def test_assigning_first_then_dropping_is_not_the_rule():
    # The case of the 4d report: rows A, B; columns a, b. Assigning first would take A-b and B-a
    # (two matches), then drop A-b; the limit gives A-a, the correct pair, and leaves B unpaired.
    costs = np.array([[0.001, 0.5], [0.002, np.nan]])
    assert 0.5 > PAIR_THRESHOLD_RAD
    assert pairs(*assign_one_to_one(costs, PAIR_THRESHOLD_RAD)) == [(0, 0)]


def test_far_under_the_limit_is_the_minimum_cost_assignment():
    costs = np.random.default_rng(0).uniform(0.0, 1.0, size=(4, 6))
    expected = pairs(*linear_sum_assignment(costs))
    assert pairs(*assign_one_to_one(costs, 1000.0)) == expected
    assert pairs(*assign_one_to_one(costs.T, 1000.0)) == sorted((c, r) for r, c in expected)


def test_cost_equal_to_the_limit_is_not_returned():
    assert pairs(*assign_one_to_one(np.array([[0.01]]), 0.01)) == []
    assert pairs(*assign_one_to_one(np.array([[0.0099999]]), 0.01)) == [(0, 0)]
    assert pairs(*assign_one_to_one(np.array([[0.01, 0.0099999]]), 0.01)) == [(0, 1)]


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
    detections, n_pairs, mean_cost, n_conflicts, n_joints_behind = associate(points, scores, available, P)
    np.testing.assert_array_equal(detections, [[0, 0, 0, 0]])
    assert n_pairs.tolist() == [6]
    assert mean_cost[0] == pytest.approx(0.0, abs=1e-9)
    assert n_conflicts == 0 and n_joints_behind == 0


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
        costs, n_behind = pair_costs(points[1], scores[1], points[3], scores[3], P[1], P[3],
                                     ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
        # cameras 1 and 3 face each other: the two mismatched pairs have 5 and 6 of their 12
        # joints behind one of them, left out of the cost; every pair still has a cost
        assert n_behind.tolist() == [[0, 5], [6, 0]]
        assert np.all(np.isfinite(costs))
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
# The pair cost is an exact angle (session 4k)
# ---------------------------------------------------------------------------------------------

# Two cameras 90 degrees apart, no distortion, exact normalised points; four joints near TARGET.
TARGET = np.array([0.0, 0.0, 1.0])
JOINT_OFFSETS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])   # (4, 3)
FOUR_JOINTS = np.arange(4)


def exact_angles(X, views, P):
    """Angle at each camera centre between the observed ray and the direction to X, by hand:
    arcsin(ray_distances / |R X + t|). X (N, 3), views (N, C, 2), P (C, 3, 4) -> (N, C) rad."""
    Xc = np.einsum("cij,nj->nci", P[:, :, :3], X) + P[:, :, 3]                    # (N, C, 3)
    return np.arcsin(ray_distances(X, views, P) / np.linalg.norm(Xc, axis=-1))


def two_cameras(distance):
    """[R | t] (2, 3, 4) of cameras at (-d, -d, 1) and (d, -d, 1) looking at TARGET (sqrt(2) d away)."""
    return np.stack([np.hstack([R, t[:, None]]) for R, t in
                     (look_at((-distance, -distance, 1.0), TARGET), look_at((distance, -distance, 1.0), TARGET))])


def turned(P, radius, phi):
    """The same camera turned about its centre, so that what it saw on its axis is seen at
    normalised radius `radius`, image direction phi. The world rays do not change."""
    alpha = np.arctan(radius)
    direction = np.array([np.sin(alpha) * np.cos(phi), np.sin(alpha) * np.sin(phi), np.cos(alpha)])
    axis = np.cross([0.0, 0.0, 1.0], direction)
    Q = Rotation.from_rotvec(alpha * axis / np.linalg.norm(axis)).as_matrix()     # Q (0, 0, 1) = direction
    return Q @ P


def centre(P):
    return -P[:, :3].T @ P[:, 3]


def normal_to_both_rays(X, P):
    """Unit (N, 3), perpendicular to X - c of both cameras of P (2, 3, 4)."""
    n = np.cross(X - centre(P[0]), X - centre(P[1]))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def ray_turned(X, P, n, angle):
    """Normalised observation of X by camera P whose ray is turned by `angle` (rad) towards n (n
    perpendicular to X - c): the projection of X + |X - c| tan(angle) n. (N, 2)."""
    distance = np.linalg.norm(X - centre(P), axis=1, keepdims=True)
    return project_points(X + distance * np.tan(angle) * n, P)


def cost_of(a, b, P, scores_a=None, scores_b=None, joints=FOUR_JOINTS):
    """pair_costs of one detection in each camera; a, b (K, 2) normalised."""
    scores_a = np.ones((1, len(a))) if scores_a is None else scores_a
    scores_b = np.ones((1, len(b))) if scores_b is None else scores_b
    return pair_costs(a[None], scores_a, b[None], scores_b, P[0], P[1], joints, JOINT_SCORE, MIN_SHARED)[0][0, 0]


def cost_before_session_4k(a, b, P):
    """The cost pair_costs had before session 4k, by hand: the mean reprojection error in
    normalised coordinates of the two-view points (weights 1). For comparison only."""
    views = np.stack([a, b], axis=1)                                               # (J, 2, 2)
    w = np.ones((len(a), 2))
    return reprojection_errors(triangulate_linear(views, w, P), views, w, P).mean()


def test_same_angular_error_costs_the_same_at_the_centre_and_near_a_corner():
    # View 2's rays are turned by 0.004 rad; then both cameras are turned about their centres so
    # that the joints are seen near a corner (radius about 0.9) instead of at the centre. The world
    # rays, so the angles between them, do not change. The cost moves by 3.9 %, not 0: the linear
    # triangulation in normalised coordinates is not invariant to turning a camera, and near the
    # corner its point lies off the common perpendicular of the two rays (session 4k, Part A).
    # The cost before session 4k moved by 51 %.
    P = two_cameras(3.0)
    X = TARGET + 0.05 * JOINT_OFFSETS
    n = normal_to_both_rays(X, P)
    new, old, radius = {}, {}, {}
    for where, Q in {"centre": P,
                     "corner": np.stack([turned(P[0], 0.9, np.pi / 4), turned(P[1], 0.9, 3 * np.pi / 4)])}.items():
        a, b = project_points(X, Q[0]), ray_turned(X, Q[1], n, 0.004)
        new[where], old[where] = cost_of(a, b, Q), cost_before_session_4k(a, b, Q)
        radius[where] = max(np.linalg.norm(a, axis=1).max(), np.linalg.norm(b, axis=1).max())
    assert radius["centre"] < 0.05 and radius["corner"] > 0.85
    assert new["corner"] / new["centre"] == pytest.approx(1.0, abs=0.05)
    assert old["corner"] / old["centre"] > 1.3


def test_at_the_image_centre_the_cost_is_the_normalised_reprojection_error():
    # The joint on both optical axes; view 2 offset by 0.003 in normalised y, out of the epipolar
    # plane (horizontal here), so the rays do not meet. Equal to first order in the offset.
    P = two_cameras(3.0)
    a, b = project_points(TARGET[None], P[0]), project_points(TARGET[None], P[1]) + np.array([[0.0, 0.003]])
    joints = np.array([0, 0, 0])                         # the same joint three times, to meet MIN_SHARED
    expected = cost_before_session_4k(a[joints], b[joints], P)
    assert cost_of(a, b, P, joints=joints) == pytest.approx(expected, rel=1e-3)
    assert expected == pytest.approx(0.0015, rel=1e-3)


def test_the_same_error_in_metres_costs_half_as_much_at_twice_the_distance():
    # The scene twice as large (cameras and joints), the same 5 mm error of view 2's joints,
    # perpendicular to both rays.
    costs = []
    for scale in (1.0, 2.0):
        P = two_cameras(3.0 * scale)
        X = TARGET + scale * 0.05 * JOINT_OFFSETS
        b = project_points(X + 0.005 * normal_to_both_rays(X, P), P[1])
        costs.append(cost_of(project_points(X, P[0]), b, P))
    assert costs[1] / costs[0] == pytest.approx(0.5, rel=1e-4)                      # 0.5000002


def test_pair_cost_triangulates_with_weights_1_not_scores():
    # Scores 0.2 and 0.95 and rays that do not meet: the cost is, exactly, the mean exact angle at
    # the points triangulated with weights 1, not at those triangulated with the scores as weights.
    P = two_cameras(3.0)
    X = TARGET + 0.05 * JOINT_OFFSETS
    a, b = project_points(X, P[0]), ray_turned(X, P[1], normal_to_both_rays(X, P), 0.004)
    cost = cost_of(a, b, P, np.full((1, 4), 0.2), np.full((1, 4), 0.95))
    views = np.stack([a, b], axis=1)                                               # (J, 2, 2)

    def by_hand(weights):
        return exact_angles(triangulate_linear(views, weights, P), views, P).mean(axis=1).sum() / 4

    assert cost == by_hand(np.ones((4, 2)))
    assert cost != by_hand(np.tile([0.2, 0.95], (4, 1)))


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
    costs, n_behind = pair_costs(points[0], scores[0], points[1], scores[1], P[0], P[1],
                                 ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
    assert np.isnan(costs[0, 0])                                                   # no joint left: no pair
    assert n_behind[0, 0] == len(ASSOCIATION_JOINTS)


def test_pair_in_front_of_the_cameras_is_unaffected():
    K, dist, P = scene()
    _, points, scores, _ = render([person(0.1, 0.2, 45)], K, dist, P, noise_px=1.0, seed=2)
    costs, n_behind = pair_costs(points[0], scores[0], points[1], scores[1], P[0], P[1],
                                 ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
    views = points[:2, 0, ASSOCIATION_JOINTS].transpose(1, 0, 2)                   # (J, 2 views, 2)
    w = np.ones((len(ASSOCIATION_JOINTS), 2))
    expected = exact_angles(triangulate_linear(views, w, P[:2]), views, P[:2]).mean()   # session 4k: the exact angle
    assert costs[0, 0] == pytest.approx(expected, rel=1e-12) and costs[0, 0] > 0
    assert n_behind[0, 0] == 0


def person_with_joints_behind(n_moved):
    """A person in front of all cameras with its first n_moved association joints moved to those
    of BEHIND_01 (behind cameras 0 and 1). returns (truth (K, 3), moved (K, 3))."""
    truth = person(0.3, -0.2, 70)
    moved = truth.copy()
    moved[ASSOCIATION_JOINTS[:n_moved]] = BEHIND_01[ASSOCIATION_JOINTS[:n_moved]]
    return truth, moved


def test_pair_with_one_joint_behind_a_camera_is_kept():
    # One of 12 joints behind cameras 0 and 1 (the real pairs of session 4f): the pair is kept,
    # and its cost is the mean exact angle over the other 11 joints.
    _, _, P = scene()
    _, moved = person_with_joints_behind(1)
    points, scores, available = exact_frame([moved], [[0, 1]], P)
    offsets = np.random.default_rng(4).uniform(-2.0, 2.0, size=(len(ASSOCIATION_JOINTS) - 1, 2)) / FOCAL_PX
    points[1, 0, ASSOCIATION_JOINTS[1:]] += offsets                                # 0-2 px on the 11 others
    views = points[:2, 0, ASSOCIATION_JOINTS].transpose(1, 0, 2)                   # (J, 2 views, 2)
    w = np.ones((len(ASSOCIATION_JOINTS), 2))
    X = triangulate_linear(views, w, P[:2])                                        # (J, 3)
    behind = np.any(point_depths(X, P[:2]) <= 0, axis=1)                           # (J,)
    assert behind.tolist() == [True] + [False] * (len(ASSOCIATION_JOINTS) - 1)
    expected = exact_angles(X[1:], views[1:], P[:2]).mean()                        # over the 11 in front
    costs, n_behind = pair_costs(points[0], scores[0], points[1], scores[1], P[0], P[1],
                                 ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
    assert costs[0, 0] == pytest.approx(expected, rel=1e-12)
    assert 0 < costs[0, 0] < PAIR_THRESHOLD_RAD
    assert n_behind[0, 0] == 1
    detections, n_pairs, mean_cost, _, n_joints_behind = associate(points, scores, available, P)
    np.testing.assert_array_equal(detections, [[0, 0, -1, -1]])
    assert n_pairs.tolist() == [1] and mean_cost[0] == pytest.approx(expected, rel=1e-12)
    assert n_joints_behind == 1


def test_too_many_joints_behind_gives_no_pair():
    _, _, P = scene()
    for n_moved, has_pair in ((len(ASSOCIATION_JOINTS) - MIN_SHARED, True),       # 3 joints left
                              (len(ASSOCIATION_JOINTS) - MIN_SHARED + 1, False)):  # 2 left
        _, moved = person_with_joints_behind(n_moved)
        points, scores, _ = exact_frame([moved], [[0, 1]], P)
        costs, n_behind = pair_costs(points[0], scores[0], points[1], scores[1], P[0], P[1],
                                     ASSOCIATION_JOINTS, JOINT_SCORE, MIN_SHARED)
        assert n_behind[0, 0] == n_moved
        assert np.isfinite(costs[0, 0]) == has_pair


def test_joints_behind_are_counted_only_in_accepted_pairs():
    # One person with 1 joint behind cameras 0 and 1 (accepted), BEHIND_23 in cameras 2 and 3
    # with all 12 joints behind (no pair): 1 joint counted, not 13.
    _, _, P = scene()
    _, moved = person_with_joints_behind(1)
    points, scores, available = exact_frame([moved, BEHIND_23], [[0, 1], [2, 3]], P)
    assert np.all(point_depths(BEHIND_23[ASSOCIATION_JOINTS], P[2:]) < 0)
    detections, _, _, _, n_joints_behind = associate(points, scores, available, P)
    np.testing.assert_array_equal(detections, [[0, 0, -1, -1]])
    assert n_joints_behind == 1
    # Two people in four cameras: the mismatched pairs of cameras 0-2 (12 joints behind) and 1-3
    # (5 and 6 behind) are not chosen, and the chosen pairs have none behind: 0 counted.
    K, dist, P = scene()
    _, points, scores, available = render([person(-0.5, 0.2, 20), person(0.6, -0.3, 160)], K, dist, P,
                                          noise_px=2.0, seed=3)
    detections, _, _, _, n_joints_behind = associate(points, scores, available, P)
    assert len(detections) == 2 and n_joints_behind == 0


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


def test_tracking_keeps_a_good_match_over_two_matches_just_under_the_limit():
    # Frame 0: tracks 0 at x = 0 and 1 at x = 0.54 m. Frame 1: persons at x = 0.05 and -0.48 m.
    # Distances: track 0 - person 0 0.05 m, track 0 - person 1 0.48 m, track 1 - person 0 0.49 m,
    # track 1 - person 1 1.02 m (above the limit). Two matches (worth 0.02 + 0.01) lose to the
    # good one (worth 0.45): person 0 continues track 0, person 1 starts track 2.
    at = lambda x: walk((x, 0.0), (0.0, 0.0), 1)[0]                                # (12, 3)
    joints = np.stack([np.stack([at(0.0), at(0.54)]), np.stack([at(0.05), at(-0.48)])])
    track_of, match_distance = track(joints, np.ones((2, 2), bool))
    assert track_of.tolist() == [[0, 1], [0, 2]]
    assert match_distance[1, 0] == pytest.approx(0.05) and np.isnan(match_distance[1, 1])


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
