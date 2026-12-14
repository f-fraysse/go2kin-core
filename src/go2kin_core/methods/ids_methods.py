"""The ids stage's methods: which detections are the same person, across cameras and frames.

Four steps, in this order (ours; sessions 4a to 4c, and the decisions of 10 and 11 Dec 2026):
1. Duplicates: in one camera and frame, two detections of the same person; one is set aside.
2. Association: per frame, detections are paired by geometry for each pair of cameras, and the
   pairs are linked into people.
3. Tracking: people are followed from frame to frame, so each keeps one identity.
4. Short tracks: tracks seen for a very short time are removed; the rest are ordered.

Every threshold is an argument with no default; the defaults and their reasons live in
pipeline/method_parameters.py. Arrays are for one frame unless stated otherwise.

Detections of one frame, padded per camera (axis order: cameras, detections, keypoints, xy):
  points    : float (C, D, K, 2), normalised image coordinates (camera.undistort_points)
  scores    : float (C, D, K), keypoint scores of the pose model
  available : bool (C, D), slot filled and kept by the duplicates step
"Association joints" are the model's association_keypoints (model facts), passed as their
indices into the K keypoints. The pair cost is an exact angle, in radians (pair_costs): it does
not depend on the resolution, lens or zoom, nor on where in the image the joints fall.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from go2kin_core.methods.dlt import point_depths, ray_distances, triangulate_linear


# ---------------------------------------------------------------------------------------------
# 1. Duplicates (ours; sessions 4a and 4b)
# ---------------------------------------------------------------------------------------------

def duplicate_distances(keypoints, scores, boxes, duplicate_keypoint_score):
    """Distance between every two detections of one camera and frame (ours, session 4a): the mean
    pixel distance between their keypoints, over the keypoints that score above
    duplicate_keypoint_score in both, divided by the square root of the area of the larger box.

    keypoints : float (D, K, 2), raw pixel coordinates in the original image (not undistorted),
                all K keypoints of the model; NaN where missing
    scores    : float (D, K), keypoint scores
    boxes     : float (D, 4), x1, y1, x2, y2, pixels, original image
    duplicate_keypoint_score : float, a keypoint counts when its score is above this in both
    returns   : float64 (D, D), dimensionless; NaN on the diagonal and where no keypoint scores
                above duplicate_keypoint_score in both detections
    """
    xy = np.asarray(keypoints, dtype=np.float64)                                   # (D, K, 2)
    good = (np.asarray(scores) > duplicate_keypoint_score) & np.all(np.isfinite(xy), axis=-1)  # (D, K)
    both = good[:, None, :] & good[None, :, :]                                     # (D, D, K)
    pixel_distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)            # (D, D, K) px
    n_shared = both.sum(axis=-1)                                                   # (D, D)
    boxes = np.asarray(boxes, dtype=np.float64)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])               # (D,) px^2
    scale = np.sqrt(np.maximum(area[:, None], area[None, :]))                      # (D, D) px
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_distance = np.where(both, pixel_distance, 0.0).sum(axis=-1) / n_shared   # (D, D) px
        distance = mean_distance / scale
    distance[n_shared == 0] = np.nan
    np.fill_diagonal(distance, np.nan)
    return distance


def mark_duplicates(distances, scores, duplicate_threshold):
    """Mark each detection of one camera and frame as kept or as a duplicate (ours, session 4a).

    The detections are taken by mean keypoint score, highest first (ties: lower index first). A
    detection is kept unless its distance to an already kept detection is below
    duplicate_threshold; then it is marked as a duplicate of the nearest such kept detection
    (ties: lower index).

    distances : float (D, D), from duplicate_distances; NaN = not duplicates
    scores    : float (D, K), keypoint scores; the mean over all K keypoints orders the detections
    duplicate_threshold : float, dimensionless
    returns   : int32 (D,), -1 if kept, otherwise the index of the detection kept in its place
    """
    mean_score = np.asarray(scores, dtype=np.float64).mean(axis=1)                 # (D,)
    duplicate_of = np.full(len(mean_score), -1, dtype=np.int32)
    kept = []
    for d in np.argsort(-mean_score, kind="stable"):
        near = [k for k in kept if distances[d, k] < duplicate_threshold]          # NaN: never near
        if near:
            duplicate_of[d] = min(near, key=lambda k: (distances[d, k], k))
        else:
            kept.append(d)
    return duplicate_of


# ---------------------------------------------------------------------------------------------
# 2. Association (ours, classical; sessions 4a and 4b, decisions of 11 Dec 2026)
# ---------------------------------------------------------------------------------------------

def pair_costs(points_i, scores_i, points_j, scores_j, projection_i, projection_j,
               association_joints, joint_score, min_shared_joints):
    """Cost of pairing each detection of camera i with each detection of camera j (ours,
    session 4a; the exact angle, session 4k, decided 14 Dec 2026): each shared joint is
    triangulated from the two views (dlt.triangulate_linear, weights 1); the cost is the mean,
    over those joints and both views, of the angle at the camera centre between the ray through
    the detected joint and the direction to the triangulated joint, in radians:

        angle = arcsin( dlt.ray_distances / |R X + t| )

    the distance from the triangulated point to the observed ray over the point's distance from
    the camera centre. The angle is exact anywhere in the image. At the image centre it equals
    the reprojection error in normalised image coordinates (the cost before session 4k); away
    from the centre that error overstates the angle, by up to (1 + r^2) at normalised radius r.

    A shared joint is an association joint that scores above joint_score in both views and
    whose two-view triangulation lies in front of both cameras (depth > 0, dlt.point_depths;
    Hartley & Zisserman 2004, sec. 21.2). A joint at or behind either camera is left out of the
    cost, as a joint under joint_score is (ours, session 4f): the linear solution treats each
    viewing ray as a full line, so rays that cross behind the cameras still give a point, and
    for a joint near the line between two cameras the rays are close to parallel. Fewer shared
    joints than min_shared_joints: no pair. Two unrelated detections whose rays cross behind
    the cameras have nearly all their joints behind, so they are no pair by that minimum.

    points_i, points_j : float (Di, K, 2), (Dj, K, 2), normalised image coordinates; NaN missing
    scores_i, scores_j : float (Di, K), (Dj, K), keypoint scores
    projection_i, projection_j : float64 (3, 4), [R | t] of each camera, world in metres
    association_joints : int (J,), indices of the association joints in K
    joint_score        : float, a joint counts when its score is above this in both views
    min_shared_joints  : int, fewer shared joints than this: no pair
    returns            : (costs float64 (Di, Dj), mean angle between observed ray and
                          triangulated point, radians; NaN = no pair;
                          n_behind int (Di, Dj), joints scoring above joint_score in both views
                          but left out because they lie at or behind a camera)
    """
    a = np.asarray(points_i, dtype=np.float64)[:, association_joints]              # (Di, J, 2)
    b = np.asarray(points_j, dtype=np.float64)[:, association_joints]              # (Dj, J, 2)
    good_a = (np.asarray(scores_i)[:, association_joints] > joint_score) & np.all(np.isfinite(a), axis=-1)
    good_b = (np.asarray(scores_j)[:, association_joints] > joint_score) & np.all(np.isfinite(b), axis=-1)
    scored = good_a[:, None, :] & good_b[None, :, :]                               # (Di, Dj, J)
    Di, Dj, J = scored.shape
    two_views = np.stack([np.broadcast_to(a[:, None], (Di, Dj, J, 2)),
                          np.broadcast_to(b[None, :], (Di, Dj, J, 2))], axis=3)    # (Di, Dj, J, 2, 2)
    two_views = two_views.reshape(-1, 2, 2)                                        # (N, 2 views, 2)
    weights = np.repeat(scored.reshape(-1, 1), 2, axis=1).astype(np.float64)       # (N, 2)
    projections = np.stack([projection_i, projection_j])                           # (2, 3, 4)
    X = triangulate_linear(two_views, weights, projections)                        # (N, 3) metres
    Xc = np.einsum("cij,nj->nci", projections[:, :, :3], X) + projections[:, :, 3]    # (N, 2, 3), camera frames
    angle = np.arcsin(ray_distances(X, two_views, projections) / np.linalg.norm(Xc, axis=-1))  # (N, 2) rad
    error = angle.mean(axis=1).reshape(Di, Dj, J)                                  # NaN if not scored
    behind_joint = np.any(point_depths(X, projections) <= 0, axis=1)               # (N,), NaN -> False
    behind = scored & behind_joint.reshape(Di, Dj, J)                              # (Di, Dj, J)
    shared = scored & ~behind                                                      # (Di, Dj, J)
    n_shared = shared.sum(axis=-1)                                                 # (Di, Dj)
    with np.errstate(invalid="ignore", divide="ignore"):
        cost = np.where(shared, error, 0.0).sum(axis=-1) / n_shared               # (Di, Dj)
    cost = np.where(n_shared >= min_shared_joints, cost, np.nan)
    return cost, behind.sum(axis=-1)


def assign_one_to_one(costs, limit):
    """One-to-one assignment of rows to columns with a limit, where leaving a row or column
    unpaired has a cost set by the limit (Kuhn 1955, Munkres 1957, via
    scipy.optimize.linear_sum_assignment; the cost of leaving one unpaired is the cost of
    non-assignment used in multi-object tracking, e.g. MATLAB's assignDetectionsToTracks and
    the lap solver's cost_limit).

    An entry costing less than the limit is allowed; one at or above it, or NaN, cannot be
    chosen. A chosen pair is worth limit - cost; an unpaired row or column is worth 0. The pairs
    returned are those of the choice with the highest total worth: a pair barely under the
    limit is worth almost nothing, so it cannot displace a good pair, and a row or column is
    left unpaired when no pair is worth it. Solved as the minimum-cost assignment of the table
    cost - limit, with 0 where an entry cannot be chosen; the chosen entries that cannot be
    chosen are dropped. An entry equal to the limit is worth 0, the same as leaving both
    unpaired, and is never returned.

    costs   : float (R, Q), >= 0, in the unit of limit; NaN = no pair
    limit   : float, the largest cost a pair may have (excluded), same unit
    returns : (rows, cols), int (M,) each, the chosen pairs, all costing less than limit
    """
    costs = np.asarray(costs, dtype=np.float64)                                    # (R, Q)
    allowed = costs < limit                                                        # (R, Q), NaN -> False
    rows, cols = linear_sum_assignment(np.where(allowed, costs - limit, 0.0))      # worth = -(cost - limit)
    keep = allowed[rows, cols]
    return rows[keep], cols[keep]


def group_pairs(pair_cameras, pair_detections, n_cameras, n_slots):
    """Groups of detections: detections are nodes, accepted pairs are edges, and each connected
    component is one group (scipy.sparse.csgraph.connected_components).

    pair_cameras    : int (E, 2), the two cameras of each accepted pair
    pair_detections : int (E, 2), the detection index of each side, in its camera
    n_cameras, n_slots : int, C and D, the shape of the frame's detection arrays
    returns         : int32 (C, D), group number of each detection (0, 1, ... in the order of
                      each group's lowest camera, then detection); -1 for a detection in no pair
    """
    pair_cameras = np.asarray(pair_cameras, dtype=np.intp).reshape(-1, 2)
    pair_detections = np.asarray(pair_detections, dtype=np.intp).reshape(-1, 2)
    node = pair_cameras * n_slots + pair_detections                                # (E, 2)
    n_nodes = n_cameras * n_slots
    graph = coo_matrix((np.ones(len(node)), (node[:, 0], node[:, 1])), shape=(n_nodes, n_nodes))
    _, labels = connected_components(graph, directed=False)                        # (C*D,)
    in_pair = np.zeros(n_nodes, dtype=bool)
    in_pair[node.ravel()] = True
    group_of = np.full(n_nodes, -1, dtype=np.int32)
    first_node = {}
    for n in np.nonzero(in_pair)[0]:                                               # nodes in (camera, detection) order
        group_of[n] = first_node.setdefault(labels[n], len(first_node))
    return group_of.reshape(n_cameras, n_slots)


def resolve_conflicts(group_of, pair_cameras, pair_detections, pair_costs):
    """Same-camera conflicts (ours, decided 11 Dec 2026): a group holding two or more detections
    of one camera keeps only one of them.

    For each group and camera with two or more detections: each one's mean cost over its accepted
    pairs (all with detections of the group's other cameras), computed on the group as it was
    before any removal; the detection with the lowest mean is kept (ties: lower index), the
    others are removed together with their pairs. One conflict is counted per camera and group.
    Then the remaining pairs are grouped again (group_pairs): removing detections splits only
    their own group, so this regroups what remains of each affected group.

    group_of        : int (C, D), from group_pairs
    pair_cameras    : int (E, 2), pair_detections : int (E, 2), the accepted pairs
    pair_costs      : float (E,), their costs (radians)
    returns         : (group_of int32 (C, D) after removal, pair_kept bool (E,),
                       n_conflicts int)
    """
    group_of = np.asarray(group_of)
    pair_cameras = np.asarray(pair_cameras, dtype=np.intp).reshape(-1, 2)
    pair_detections = np.asarray(pair_detections, dtype=np.intp).reshape(-1, 2)
    pair_costs = np.asarray(pair_costs, dtype=np.float64)
    C, D = group_of.shape
    removed = np.zeros((C, D), dtype=bool)
    n_conflicts = 0
    for g in range(group_of.max(initial=-1) + 1):
        for c in range(C):
            members = np.nonzero(group_of[c] == g)[0]
            if len(members) < 2:
                continue
            n_conflicts += 1
            mean_cost = [pair_costs[np.any((pair_cameras == c) & (pair_detections == d), axis=1)].mean()
                         for d in members]
            winner = members[np.argmin(mean_cost)]
            removed[c, members[members != winner]] = True
    pair_kept = ~removed[pair_cameras, pair_detections].any(axis=1)                # (E,)
    group_of = group_pairs(pair_cameras[pair_kept], pair_detections[pair_kept], C, D)
    return group_of, pair_kept, n_conflicts


def persons_from_groups(group_of, pair_cameras, pair_detections, pair_costs, min_cameras):
    """The persons of a frame: the groups that hold detections from at least min_cameras
    cameras (ours, session 4a). Detections in smaller groups are unassigned.

    group_of        : int (C, D), from resolve_conflicts; at most one detection per camera and group
    pair_cameras    : int (E, 2), pair_detections : int (E, 2), the pairs kept by resolve_conflicts
    pair_costs      : float (E,), their costs (radians)
    min_cameras     : int
    returns         : (person_detections int32 (P, C), detection index of each person in each
                       camera, -1 if none; rows ordered by their lowest (camera, detection) and
                       carrying no identity;
                       person_n_pairs int32 (P,), accepted pairs inside the group;
                       person_mean_cost float64 (P,), mean cost of those pairs, radians)
    """
    group_of = np.asarray(group_of)
    pair_cameras = np.asarray(pair_cameras, dtype=np.intp).reshape(-1, 2)
    pair_detections = np.asarray(pair_detections, dtype=np.intp).reshape(-1, 2)
    pair_costs = np.asarray(pair_costs, dtype=np.float64)
    C = group_of.shape[0]
    pair_group = group_of[pair_cameras[:, 0], pair_detections[:, 0]]               # (E,)
    rows, n_pairs, mean_cost = [], [], []
    for g in range(group_of.max(initial=-1) + 1):
        cameras, detections = np.nonzero(group_of == g)                            # sorted by camera
        if len(np.unique(cameras)) != len(cameras):
            raise ValueError(f"group {g} holds two detections of one camera: resolve_conflicts first")
        if len(cameras) < min_cameras:
            continue
        row = np.full(C, -1, dtype=np.int32)
        row[cameras] = detections
        in_group = pair_group == g
        rows.append(row)
        n_pairs.append(int(in_group.sum()))
        mean_cost.append(pair_costs[in_group].mean())
    person_detections = np.array(rows, dtype=np.int32).reshape(-1, C)
    return person_detections, np.array(n_pairs, dtype=np.int32), np.array(mean_cost, dtype=np.float64)


def associate_frame(points, scores, available, projections, association_joints, joint_score,
                    min_shared_joints, pair_threshold_rad, min_cameras):
    """Association of one frame (ours, classical; sessions 4a and 4b): pair costs for each pair
    of cameras i < j (pair_costs); per camera pair, detections are paired one to one with
    pair_threshold_rad as the limit (assign_one_to_one): only pairs costing less than it can be
    chosen, and the pairs chosen are those whose total amount under it is largest, so a
    detection is left unpaired when no pair is worth it; groups (group_pairs), same-camera
    conflicts (resolve_conflicts) and persons (persons_from_groups).

    points      : float (C, D, K, 2), normalised image coordinates; NaN where missing
    scores      : float (C, D, K), keypoint scores
    available   : bool (C, D), detection present and kept by the duplicates step
    projections : float64 (C, 3, 4), [R | t] of each camera, world in metres
    association_joints : int (J,), indices of the association joints in K
    joint_score        : float, a joint counts in a pair when it scores above this in both views
    min_shared_joints  : int, fewer shared joints than this: no pair
    pair_threshold_rad : float, radians (the exact angle of pair_costs); the limit of the assignment:
                         the largest pair cost (excluded) and the cost of leaving a detection
                         unpaired
    min_cameras        : int, fewest cameras a person is seen by
    returns     : (person_detections int32 (P, C), -1 if none; person_n_pairs int32 (P,);
                   person_mean_cost float64 (P,), radians; n_conflicts int;
                   n_joints_behind int, the joints left out of a pair's cost because they lie
                   at or behind a camera (pair_costs), in the pairs chosen by the assignment;
                   summed over the camera pairs)
    """
    available = np.asarray(available, dtype=bool)
    C, D = available.shape
    cameras, detections, costs = [], [], []
    n_joints_behind = 0
    for i in range(C):
        for j in range(i + 1, C):
            di, dj = np.nonzero(available[i])[0], np.nonzero(available[j])[0]
            if len(di) == 0 or len(dj) == 0:
                continue
            cost, n_behind = pair_costs(points[i, di], scores[i, di], points[j, dj], scores[j, dj],
                                        projections[i], projections[j], association_joints,
                                        joint_score, min_shared_joints)            # (Di, Dj) each
            for r, k in zip(*assign_one_to_one(cost, pair_threshold_rad)):
                cameras.append((i, j))
                detections.append((di[r], dj[k]))
                costs.append(cost[r, k])
                n_joints_behind += int(n_behind[r, k])
    pair_cameras = np.array(cameras, dtype=np.intp).reshape(-1, 2)
    pair_detections = np.array(detections, dtype=np.intp).reshape(-1, 2)
    costs = np.array(costs, dtype=np.float64)
    group_of = group_pairs(pair_cameras, pair_detections, C, D)
    group_of, pair_kept, n_conflicts = resolve_conflicts(group_of, pair_cameras, pair_detections, costs)
    person_detections, person_n_pairs, person_mean_cost = persons_from_groups(
        group_of, pair_cameras[pair_kept], pair_detections[pair_kept], costs[pair_kept], min_cameras)
    return person_detections, person_n_pairs, person_mean_cost, n_conflicts, n_joints_behind


# ---------------------------------------------------------------------------------------------
# 3. Tracking (ours; session 4c, decisions of 10 Dec 2026)
# ---------------------------------------------------------------------------------------------

def person_joints(points, scores, person_detections, projections, association_joints, joint_score):
    """3D association joints of each person of one frame (ours, session 4c): each joint
    triangulated (dlt.triangulate_linear, weights 1) from the person's cameras in which it scores
    above joint_score. A joint that triangulates at or behind any of the cameras used for it
    (depth <= 0, dlt.point_depths; Hartley & Zisserman 2004, sec. 21.2) is missing (decided
    11 Dec 2026): the linear solution treats each viewing ray as a full line, so rays that cross
    behind the cameras still give a point.

    points      : float (C, D, K, 2), normalised image coordinates; NaN where missing
    scores      : float (C, D, K), keypoint scores
    person_detections : int (P, C), detection index of each person in each camera, -1 if none
    projections : float64 (C, 3, 4), [R | t] of each camera, world in metres
    association_joints : int (J,), indices of the association joints in K
    joint_score : float
    returns     : float64 (P, J, 3), world, metres; NaN where a joint has fewer than 2 such
                  cameras or lies at or behind one of them
    """
    person_detections = np.asarray(person_detections)
    P, C = person_detections.shape
    J = len(association_joints)
    seen = person_detections >= 0                                                  # (P, C)
    detection = np.where(seen, person_detections, 0)                               # (P, C)
    camera = np.arange(C)[None, :]                                                 # (1, C)
    xy = np.asarray(points)[camera, detection][:, :, association_joints]           # (P, C, J, 2)
    score = np.asarray(scores)[camera, detection][:, :, association_joints]        # (P, C, J)
    used = seen[..., None] & (score > joint_score) & np.all(np.isfinite(xy), axis=-1)   # (P, C, J)
    used = used.transpose(0, 2, 1).reshape(-1, C)                                  # (P*J, C)
    X = triangulate_linear(xy.transpose(0, 2, 1, 3).reshape(-1, C, 2),             # (P*J, C, 2)
                           used.astype(np.float64), projections)                   # (P*J, 3)
    behind = np.any(used & (point_depths(X, projections) <= 0), axis=1)            # (P*J,)
    X[behind] = np.nan
    return X.reshape(P, J, 3)


def pose_distances(poses_a, poses_b, min_shared_joints):
    """Distance between every two poses (ours, session 4c): the mean 3D distance over the joints
    present in both.

    poses_a : float (A, J, 3), poses_b : float (B, J, 3), world, metres; NaN where missing
    min_shared_joints : int, fewer joints present in both than this: no distance
    returns : float64 (A, B), metres; NaN = no distance
    """
    a, b = np.asarray(poses_a, dtype=np.float64), np.asarray(poses_b, dtype=np.float64)
    distance = np.linalg.norm(a[:, None] - b[None, :], axis=-1)                    # (A, B, J), NaN if missing
    shared = np.isfinite(distance)
    n_shared = shared.sum(axis=-1)                                                 # (A, B)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(shared, distance, 0.0).sum(axis=-1) / n_shared
    return np.where(n_shared >= min_shared_joints, mean, np.nan)


def track_persons(joints, present, fps, track_memory_s, track_distance_m, min_shared_joints):
    """Follow the persons from frame to frame (ours, session 4c; fixed distance limit, decided
    10 Dec 2026). Over all frames, in order.

    A track remembers the 3D joints of its person at the last frame it was seen; the whole pose
    is replaced at each match; there is no motion prediction. At each frame s:
    - every track whose time since it was last seen, (s - last frame) / fps, is longer than
      track_memory_s is closed; a closed track is never matched again;
    - distances between the open tracks' remembered poses and the frame's persons
      (pose_distances); tracks and persons are matched one to one with track_distance_m as the
      limit (assign_one_to_one): only distances less than it can be chosen, and the matches
      chosen are those whose total amount under it is largest, so a person is left unmatched
      when no match is worth it;
    - a matched person continues its track; an unmatched person starts a new track (new tracks
      numbered in order of creation, persons in row order).

    joints  : float (S, P, J, 3), each person's 3D association joints (person_joints), metres;
              rows padded per frame
    present : bool (S, P), the row holds a person in that frame
    fps     : float, frames per second of the common timeline (the same for every camera)
    track_memory_s    : float, seconds
    track_distance_m  : float, metres
    min_shared_joints : int, for pose_distances
    returns : (track_of int32 (S, P), track number of each person, -1 for empty rows;
               match_distance float64 (S, P), metres, the distance at which the person was
               matched to its track; NaN where a track starts and for empty rows)
    """
    joints = np.asarray(joints, dtype=np.float64)
    present = np.asarray(present, dtype=bool)
    S, P = present.shape
    track_of = np.full((S, P), -1, dtype=np.int32)
    match_distance = np.full((S, P), np.nan)
    last_frame, last_pose, is_open = [], [], []
    for s in range(S):
        for k in range(len(is_open)):
            if is_open[k] and (s - last_frame[k]) / fps > track_memory_s:
                is_open[k] = False
        open_tracks = [k for k in range(len(is_open)) if is_open[k]]
        persons = np.nonzero(present[s])[0]
        matched = set()
        if open_tracks and len(persons):
            distance = pose_distances(np.stack([last_pose[k] for k in open_tracks]), joints[s, persons],
                                      min_shared_joints)                           # (T_open, P_s)
            for r, c in zip(*assign_one_to_one(distance, track_distance_m)):
                k, p = open_tracks[r], persons[c]
                track_of[s, p] = k
                match_distance[s, p] = distance[r, c]
                last_frame[k], last_pose[k] = s, joints[s, p]
                matched.add(p)
        for p in persons:
            if p not in matched:
                track_of[s, p] = len(is_open)
                last_frame.append(s)
                last_pose.append(joints[s, p])
                is_open.append(True)
    return track_of, match_distance


def track_statistics(track_of, match_distance):
    """Per-track summary of a tracking result (ours, session 4c).

    track_of       : int (S, P), track number of each person, -1 for none; T = max + 1 tracks
    match_distance : float (S, P), metres, from track_persons
    returns        : (first_frame int32 (T,), last_frame int32 (T,), frames_seen int32 (T,),
                      longest_gap_frames int32 (T,), the longest run of unseen frames the track
                      bridged, 0 if none; largest_match_distance_m float64 (T,), NaN if the track
                      was never matched after it started). A track number with no frame has
                      first_frame = last_frame = -1 and frames_seen = 0.
    """
    track_of = np.asarray(track_of)
    match_distance = np.asarray(match_distance, dtype=np.float64)
    T = int(track_of.max(initial=-1)) + 1
    first_frame = np.full(T, -1, dtype=np.int32)
    last_frame = np.full(T, -1, dtype=np.int32)
    frames_seen = np.zeros(T, dtype=np.int32)
    longest_gap = np.zeros(T, dtype=np.int32)
    largest_distance = np.full(T, np.nan)
    for k in range(T):
        here = track_of == k                                                       # (S, P)
        frames = np.nonzero(here.any(axis=1))[0]
        if len(frames) == 0:
            continue
        first_frame[k], last_frame[k], frames_seen[k] = frames[0], frames[-1], len(frames)
        longest_gap[k] = (np.diff(frames) - 1).max() if len(frames) > 1 else 0
        distances = match_distance[here]
        if np.isfinite(distances).any():
            largest_distance[k] = np.nanmax(distances)
    return first_frame, last_frame, frames_seen, longest_gap, largest_distance


# ---------------------------------------------------------------------------------------------
# 4. Short tracks and order (ours; decided 10 Dec 2026 after session 4c)
# ---------------------------------------------------------------------------------------------

def remove_short_tracks(track_of, fps, min_time_seen_s):
    """Remove the tracks seen for less than min_time_seen_s (ours, decided 10 Dec 2026). The time
    seen of a track is the number of frames in which it has a person divided by the frame rate,
    not its first-to-last span. The persons of a removed track become unassigned.

    track_of        : int (S, P), track number of each person, -1 for none
    fps             : float, frames per second of the common timeline
    min_time_seen_s : float, seconds
    returns         : (track_of int32 (S, P), removed tracks set to -1, other numbers unchanged;
                       n_tracks_removed int; n_frames_removed int, frames seen by the removed
                       tracks, summed)
    """
    track_of = np.asarray(track_of)
    T = int(track_of.max(initial=-1)) + 1
    frames_seen = np.bincount(track_of[track_of >= 0], minlength=T)                # (T,), one person per track and frame
    short = (frames_seen > 0) & (frames_seen / fps < min_time_seen_s)              # (T,)
    removed = np.isin(track_of, np.nonzero(short)[0])                              # (S, P)
    out = np.where(removed, -1, track_of).astype(np.int32)
    return out, int(short.sum()), int(frames_seen[short].sum())


def order_tracks(track_of):
    """Renumber the tracks by frames seen, most first; ties by first frame, earliest first, then
    by old number (ours, decided 10 Dec 2026). Track numbers with no frame are dropped.

    track_of : int (S, P), track number of each person, -1 for none
    returns  : (track_of int32 (S, P), renumbered 0 .. T' - 1;
                old_track int (T',), the old number of each new track)
    """
    track_of = np.asarray(track_of)
    T = int(track_of.max(initial=-1)) + 1
    frames, rows = np.nonzero(track_of >= 0)
    tracks = track_of[frames, rows]
    frames_seen = np.bincount(tracks, minlength=T)                                 # (T,)
    first_frame = np.full(T, track_of.shape[0])
    np.minimum.at(first_frame, tracks, frames)                                     # (T,)
    used = np.nonzero(frames_seen > 0)[0]
    old_track = used[np.lexsort((used, first_frame[used], -frames_seen[used]))]    # last key sorts first
    new_number = np.full(T + 1, -1, dtype=np.int32)                                # last entry: for -1
    new_number[old_track] = np.arange(len(old_track))
    out = new_number[track_of]                                                     # -1 indexes the last entry
    return out, old_track
