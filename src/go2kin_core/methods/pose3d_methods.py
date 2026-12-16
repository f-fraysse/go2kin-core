"""The pose3d stage's methods: one 3D point per person, frame and keypoint, from the cameras that
see it, and the choice of which cameras to use.

The rule is Pose2Sim's camera selection in its triangulation step (Pagnon, Domalain & Reveret
2022, Pose2Sim, J. Open Source Softw. 7(77), 4362), with two changes decided on 14 Dec 2026 (ours,
sessions 5c and 5d):

1. Solve the point from all its available cameras by weighted linear triangulation
   (dlt.triangulate_linear, keypoint scores as weights).
2. The set passes if the point is in front of every camera of the set and the mean residual over
   the set's cameras is at most the threshold.
3. If it fails, try every set with one camera fewer; among those that pass, take the lowest mean
   residual. If none passes, try every set with two fewer, and so on.
4. Stop at the minimum set size, min(min_cameras_to_solve, cameras available for the point).
5. If no set passes, the point is missing.

Change 1: the residual is a distance in metres, from the 3D point to each camera's ray
(dlt.ray_distances), not a reprojection error in pixels. Session 5d found residuals closer to
constant across camera distances in metres than as an angle.
Change 2: the minimum set size depends on how many cameras were available, not one global
minimum. Two cameras cannot check themselves (an error along the epipolar line is invisible);
three can detect a fault but not say which camera is wrong; four or more can. In session 5d the
gross errors all came from points that fell to two cameras while more were available.

Every threshold is an argument with no default; the defaults and their reasons live in
pipeline/method_parameters.py. The points are any mix of persons, frames and keypoints, flattened
to N; the methods do not know which.
"""

import itertools

import numpy as np

from go2kin_core.methods.dlt import point_depths, ray_distances, triangulate_linear

# camera_state values
NOT_AVAILABLE, AVAILABLE_NOT_USED, USED = 0, 1, 2


def _solve_and_test_set(points_2d, scores, projections, in_set, residual_threshold_m):
    """Solve each point from one set of cameras and test the set (ours, session 5e: steps 1 and 2
    of the module's rule).

    The solve is dlt.triangulate_linear with the set's keypoint scores as weights and weight 0 for
    the other cameras. The set passes for a point when the point's depth is > 0 in every camera of
    the set (dlt.point_depths) and the mean over the set of the ray distances (dlt.ray_distances)
    is finite and at most residual_threshold_m.

    points_2d            : float64 (n, C, 2), normalised image coordinates; finite in the set
    scores               : float64 (n, C), keypoint scores, > 0 in the set
    projections          : float64 (C, 3, 4), [R | t], world in metres
    in_set               : bool (C,), the cameras of the set, at least 2
    residual_threshold_m : float, metres, > 0; inf accepted
    returns              : X float64 (n, 3), world, metres; mean float64 (n,), metres;
                           passes bool (n,)
    """
    weights = np.where(in_set[None, :], scores, 0.0)                          # (n, C)
    with np.errstate(divide="ignore", invalid="ignore"):                      # point at infinity -> not finite
        X = triangulate_linear(points_2d, weights, projections)               # (n, 3)
        in_front = np.all(point_depths(X, projections)[:, in_set] > 0, axis=1)       # (n,)
        mean = ray_distances(X, points_2d, projections)[:, in_set].mean(axis=1)      # (n,)
        passes = in_front & np.isfinite(mean) & (mean <= residual_threshold_m)
    return X, mean, passes


def triangulate_with_selection(points_2d, scores, available, projections, residual_threshold_m,
                               min_cameras_to_solve):
    """3D point of each 2D observation set, from the cameras chosen by the module's rule: the
    largest set of available cameras that passes, down to min(min_cameras_to_solve, cameras available)
    (Pose2Sim's camera selection, Pagnon et al. 2022, with the residual in metres and the minimum
    set size per point: ours, sessions 5c to 5e, decided 14 Dec 2026).

    Set sizes are tried from the number of cameras available down to the minimum; within a size
    every set in itertools.combinations order over the camera axis. Among the passing sets of a
    size the lowest mean residual wins; a tie goes to the first set in that order. A point with
    fewer than 2 cameras available is missing.

    Vectorised over points: the loop runs over the sets of cameras (at most 2^C - C - 1), and each
    set is solved at once for every point still undecided that has all its cameras available and
    for which its size is allowed. A point is only solved at the sizes it needs.

    points_2d            : float (N, C, 2), normalised image coordinates
                           (camera.undistort_points); finite wherever available, NaN allowed elsewhere
    scores               : float (N, C), keypoint scores, the weights of the solve; > 0 wherever
                           available
    available            : bool (N, C), the cameras that may be used for each point
    projections          : float64 (C, 3, 4), P = [R | t] (camera.normalised_projection_matrix),
                           world in metres
    residual_threshold_m : float, metres, > 0: the largest mean ray distance of a passing set;
                           math.inf = every set in front of its cameras passes (never drop)
    min_cameras_to_solve : int, >= 2: the smallest set used for a point with at least this many
                           cameras available
    returns              : points_3d    float64 (N, 3), world, metres; NaN where missing
                           camera_state uint8 (N, C), 0 = not available, 1 = available and not
                                        used, 2 = used; no 2 for a missing point
                           residuals    float64 (N, C), metres, distance from the point to each
                                        available camera's ray (used or not); NaN where the
                                        camera is not available or the point is missing
    """
    points_2d = np.asarray(points_2d, dtype=np.float64)                       # (N, C, 2)
    scores = np.asarray(scores, dtype=np.float64)                             # (N, C)
    available = np.asarray(available, dtype=bool)                             # (N, C)
    projections = np.asarray(projections, dtype=np.float64)                   # (C, 3, 4)
    N, C = available.shape
    if points_2d.shape != (N, C, 2) or scores.shape != (N, C) or projections.shape != (C, 3, 4):
        raise ValueError(f"shapes do not match: points_2d {points_2d.shape}, scores {scores.shape}, "
                         f"available {available.shape}, projections {projections.shape}")
    if (isinstance(min_cameras_to_solve, bool) or not isinstance(min_cameras_to_solve, (int, np.integer))
            or min_cameras_to_solve < 2):
        raise ValueError(f"min_cameras_to_solve must be an integer >= 2, got {min_cameras_to_solve!r}")
    if not residual_threshold_m > 0:                                          # also rejects NaN
        raise ValueError(f"residual_threshold_m must be > 0 (inf accepted), got {residual_threshold_m!r}")
    unusable = available & ~(np.all(np.isfinite(points_2d), axis=-1) & (scores > 0))     # (N, C)
    if unusable.any():
        raise ValueError(f"{int(unusable.sum())} available camera(s) have a non-finite 2D point "
                         f"or a score <= 0")

    n_available = available.sum(axis=1)                                       # (N,)
    min_size = np.minimum(min_cameras_to_solve, n_available)                  # (N,)
    points_3d = np.full((N, 3), np.nan)
    used = np.zeros((N, C), dtype=bool)
    decided = np.zeros(N, dtype=bool)
    for size in range(C, 1, -1):
        trying = ~decided & (n_available >= size) & (min_size <= size)       # (N,)
        if not trying.any():
            continue
        best_mean = np.full(N, np.inf)                                        # lowest passing mean so far
        best_X = np.full((N, 3), np.nan)
        best_set = np.zeros((N, C), dtype=bool)
        for cameras in itertools.combinations(range(C), size):
            in_set = np.zeros(C, dtype=bool)
            in_set[list(cameras)] = True
            rows = np.flatnonzero(trying & np.all(available[:, in_set], axis=1))
            if rows.size == 0:
                continue
            X, mean, passes = _solve_and_test_set(points_2d[rows], scores[rows], projections, in_set,
                                                  residual_threshold_m)
            better = passes & (mean < best_mean[rows])                        # strict: ties keep the first set
            best_mean[rows[better]] = mean[better]
            best_X[rows[better]] = X[better]
            best_set[rows[better]] = in_set
        found = np.isfinite(best_mean)                                        # (N,), a set of this size passed
        points_3d[found] = best_X[found]
        used[found] = best_set[found]
        decided |= found

    camera_state = np.where(used, USED, np.where(available, AVAILABLE_NOT_USED, NOT_AVAILABLE)).astype(np.uint8)
    residuals = np.where(available, ray_distances(points_3d, points_2d, projections), np.nan)   # (N, C)
    return points_3d, camera_state, residuals
