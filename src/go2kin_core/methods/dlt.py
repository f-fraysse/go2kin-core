"""Projection, linear triangulation (DLT), depth and reprojection error, shared by the ids
methods and, later, the triangulation stage. Plain geometry: no camera model (distortion) here.

The functions work with any consistent pair of 2D coordinates and (3, 4) projection matrices:
normalised image coordinates with P = [R | t] (camera.normalised_projection_matrix), or
undistorted pixels with P = K [R | t]. The ids methods pass normalised coordinates with [R | t].
There is no Hartley normalisation of the 2D points (H&Z 2004, sec. 4.4.4): normalised image
coordinates are already of order 1.
"""

import numpy as np


def project_points(points_3d, projection_matrix):
    """Pinhole projection x = P X, dehomogenised (Hartley & Zisserman 2004, sec. 6.1).

    With P = [R | t] (camera.normalised_projection_matrix) the result is in normalised image
    coordinates; with P = K [R | t] it would be in undistorted pixels. Points behind the camera
    are projected all the same (no check on the sign of the depth; see point_depths).

    points_3d         : float (..., 3), world points, metres; NaN where missing
    projection_matrix : float64 (3, 4), P
    returns           : float64 (..., 2), image coordinates in the units P gives; NaN in, NaN out
    """
    X = np.asarray(points_3d, dtype=np.float64)
    P = np.asarray(projection_matrix, dtype=np.float64)
    x = X @ P[:, :3].T + P[:, 3]                       # (..., 3) homogeneous image coordinates
    return x[..., :2] / x[..., 2:3]                    # (..., 2)


def build_dlt_rows(points_2d, weights, projections):
    """Weighted DLT system, one per 3D point (Hartley & Zisserman 2004, sec. 12.2).

    points_2d   : float (N, C, 2), 2D coordinates per point and camera (normalised image
                  coordinates for the ids methods); any value, even NaN, where the weight is 0
    weights     : float (N, C), weight of each view, >= 0; 0 = view not used
    projections : float64 (C, 3, 4), projection matrices matching points_2d, world in metres
    returns     : float64 (N, 2C, 4), rows x*p3 - p1 and y*p3 - p2 for each view; zero rows
                  for views not used
    """
    weights = np.asarray(weights, dtype=np.float64)
    used = weights > 0                                                        # (N, C)
    xy = np.where(used[..., None], points_2d, 0.0).astype(np.float64)         # (N, C, 2), unused -> 0
    x, y = xy[..., 0:1], xy[..., 1:2]                                         # (N, C, 1)
    p1, p2, p3 = projections[:, 0], projections[:, 1], projections[:, 2]      # (C, 4)
    row_x = weights[..., None] * (x * p3 - p1)                                # (N, C, 4)
    row_y = weights[..., None] * (y * p3 - p2)
    return np.concatenate([row_x, row_y], axis=1)                             # (N, 2C, 4)


def solve_homogeneous(A):
    """Least-squares solution of A X = 0 with |X| = 1 (Hartley & Zisserman 2004, sec. A5.3).

    A       : float64 (N, 2C, 4), one system per point, finite
    returns : float64 (N, 3), points in world coordinates (metres)
    """
    _, _, Vt = np.linalg.svd(A)              # all N systems at once
    return Vt[:, -1, :3] / Vt[:, -1, 3:]     # last right singular vector, dehomogenised


def triangulate_linear(points_2d, weights, projections):
    """Linear triangulation of each point from its used views: build_dlt_rows then
    solve_homogeneous (Hartley & Zisserman 2004, sec. 12.2), for the points with at least 2 used
    views (ours, session 4d: the rule and its NaN).

    A view is used when its weight is > 0 and its 2D point is finite.

    points_2d   : float (N, C, 2), 2D coordinates per point and camera; NaN where missing
    weights     : float (N, C), weight of each view, >= 0; 0 = view not used (1 = unweighted)
    projections : float64 (C, 3, 4), projection matrices matching points_2d, world in metres
    returns     : float64 (N, 3), world points, metres; NaN where fewer than 2 views are used
    """
    points_2d = np.asarray(points_2d, dtype=np.float64)
    finite = np.all(np.isfinite(points_2d), axis=-1)                          # (N, C)
    weights = np.where(finite, np.asarray(weights, dtype=np.float64), 0.0)    # (N, C)
    ok = (weights > 0).sum(axis=1) >= 2                                       # (N,)
    out = np.full((points_2d.shape[0], 3), np.nan)
    if ok.any():
        out[ok] = solve_homogeneous(build_dlt_rows(points_2d[ok], weights[ok], projections))
    return out


def point_depths(points_3d, projections):
    """Depth of each point in each camera: the third coordinate of P [X; 1] (Hartley &
    Zisserman 2004, sec. 21.2, front and back of a camera). A point is in front of a camera
    when its depth is > 0 (cheirality).

    Why it is checked (ours, decided 11 Dec 2026): the linear triangulation treats each viewing
    ray as a full line through the camera centre, so the lines of two unrelated detections can
    cross behind the cameras with a small reprojection error. A point at or behind a camera
    that observes it cannot have been seen by it.

    points_3d   : float (N, 3), world points, metres; NaN where missing
    projections : float64 (C, 3, 4), P = [R | t] or K [R | t] with K's last row (0, 0, 1);
                  for both, the third row is that of [R | t]
    returns     : float64 (N, C), depth z_cam = (R X + t)_z, metres; NaN in, NaN out
    """
    X = np.asarray(points_3d, dtype=np.float64)                               # (N, 3)
    p3 = np.asarray(projections, dtype=np.float64)[:, 2]                      # (C, 4), third rows
    return X @ p3[:, :3].T + p3[:, 3]                                         # (N, C)


def reprojection_errors(points_3d, points_2d, weights, projections):
    """Distance between each observation and the projection of its 3D point (Hartley &
    Zisserman 2004, sec. 12.1, the geometric error).

    points_3d   : float (N, 3), world points, metres; NaN where missing
    points_2d   : float (N, C, 2), observed 2D coordinates per point and camera
    weights     : float (N, C), weight of each view; 0 = view not used
    projections : float64 (C, 3, 4), projection matrices matching points_2d
    returns     : float64 (N, C), distance in the units of points_2d (radians, small-angle, for
                  normalised image coordinates); NaN where the view is not used or a point is NaN
    """
    projected = np.stack([project_points(points_3d, P) for P in projections], axis=1)   # (N, C, 2)
    errors = np.linalg.norm(projected - points_2d, axis=-1)                              # (N, C)
    return np.where(np.asarray(weights) > 0, errors, np.nan)


def ray_distances(points_3d, points_2d, projections):
    """Perpendicular distance from each 3D point to the viewing ray of each of its observations:
    the line through the camera centre in the direction of the observation (ours, session 5d,
    14 Dec 2026; the same quantity mc_reconstruction (CAMERA, University of Bath) tests in its
    RANSAC).

    In the camera's frame the point is Xc = R X + t and the ray's unit direction is
    d = (x, y, 1) / |(x, y, 1)|; the distance is |Xc - (Xc . d) d|. It is exact anywhere in the
    image, unlike a reprojection error in normalised coordinates times the distance to the camera,
    which overstates it away from the image centre. The distance is to the full line: a point
    behind the camera is not detected here (see point_depths).

    points_3d   : float (N, 3), world points, metres; NaN where missing
    points_2d   : float (N, C, 2), observations in normalised image coordinates; NaN where missing
    projections : float64 (C, 3, 4), P = [R | t] (camera.normalised_projection_matrix), R
                  orthonormal; not K [R | t]
    returns     : float64 (N, C), distance, metres; NaN where the point or the observation is NaN
    """
    X = np.asarray(points_3d, dtype=np.float64)                               # (N, 3)
    xy = np.asarray(points_2d, dtype=np.float64)                              # (N, C, 2)
    P = np.asarray(projections, dtype=np.float64)
    R, t = P[:, :, :3], P[:, :, 3]                                            # (C, 3, 3), (C, 3)
    Xc = np.einsum("cij,nj->nci", R, X) + t                                   # (N, C, 3), camera frame
    ray = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], axis=-1)        # (N, C, 3), (x, y, 1)
    d = ray / np.linalg.norm(ray, axis=-1, keepdims=True)                     # (N, C, 3), unit
    along = np.sum(Xc * d, axis=-1, keepdims=True)                            # (N, C, 1), Xc . d
    return np.linalg.norm(Xc - along * d, axis=-1)                            # (N, C)
