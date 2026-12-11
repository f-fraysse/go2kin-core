"""The camera model: pixels <-> normalised image coordinates, and projection of world points.

One shared place for the camera model (CLAUDE.md: "one camera model per calibration, applied by
one shared function"). The calibration (Caliscope) fits the Brown-Conrady distortion with OpenCV,
so OpenCV also applies it here; it is not rewritten.

Normalised image coordinates: pixel coordinates after undistortion, with the principal point
subtracted and divided by the focal length, x = (u - cx) / fx, y = (v - cy) / fy of the ideal
(undistorted) image. One unit is one focal length; a small distance in these coordinates is an
angle in radians (exactly so at the image centre). A distance in normalised coordinates times
focal_length(K) is a distance in pixels.

Conventions (OpenCV): x_cam = R @ X_world + t, world in metres; intrinsic matrix
K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], pixels. The model has no skew: K[0, 1] must be 0
(decided 26 Nov 2026), and a matrix with skew is refused.
"""

import cv2
import numpy as np

# Stopping rule of OpenCV's iterative undistortion (cv2.undistortPointsIter).
# Iteration limit, count. Session 4a Step 2 (assoc_data.undistort_pixels): OpenCV's default of 5
# iterations left points far outside the image unconverged; with 100, points inside the image
# round-trip within 0.0002 px.
UNDISTORT_MAX_ITERATIONS = 100
# Tolerance, pixels: OpenCV stops when the re-distorted estimate is this close to the observed
# pixel. Session 4a Step 2. It is about the float64 round-off of a pixel coordinate, so in
# practice the iteration limit decides when the iteration stops.
UNDISTORT_TOLERANCE_PX = 1e-12
# Round-trip check, pixels: an undistorted point distorted again must land this close to its
# observed pixel, else it is set to NaN. Session 4a: points inside the image came back within
# 0.0002 px (a 50x margin); the 7 points that did not converge, all outside the image and with
# scores 0.12-0.18, were 1.6 to 1722 px off (session4a_report.md, decision 7; check_undist.py).
ROUND_TRIP_TOLERANCE_PX = 0.01


def _check_no_skew(intrinsic_matrix):
    """Refuse an intrinsic matrix with skew."""
    if intrinsic_matrix[0, 1] != 0.0:
        raise ValueError(f"intrinsic matrix has skew K[0, 1] = {intrinsic_matrix[0, 1]!r}: "
                         "the camera model has no skew (fixed at 0, decided 26 Nov 2026)")


def _check_model(intrinsic_matrix, model):
    """Refuse a matrix with skew and a model this module does not apply."""
    _check_no_skew(intrinsic_matrix)
    if model == "kannala_brandt":
        raise NotImplementedError("camera model 'kannala_brandt' is not supported by this function yet")
    if model not in ("brown_conrady", "pinhole"):
        raise ValueError(f"unknown camera model {model!r} (expected 'brown_conrady' or 'pinhole')")


def distort_points(points, intrinsic_matrix, distortions, model):
    """Normalised image coordinates -> pixel coordinates in the original image: the forward
    camera model (OpenCV cv2.projectPoints of (x, y, 1) with zero rotation and translation;
    Brown-Conrady distortion, Brown 1966, Conrady 1919, in OpenCV's form).

    points           : float (..., 2), normalised image coordinates; NaN where missing
    intrinsic_matrix : float64 (3, 3), K, pixels; no skew
    distortions      : float64 (5,), k1, k2, p1, p2, k3 (OpenCV order); unused for 'pinhole'
    model            : 'brown_conrady' or 'pinhole' (as in calibration.json);
                       'kannala_brandt' raises NotImplementedError
    returns          : float64 (..., 2), pixel coordinates in the original image; NaN in, NaN out
    """
    K = np.asarray(intrinsic_matrix, dtype=np.float64)
    _check_model(K, model)
    points = np.asarray(points, dtype=np.float64)
    flat = points.reshape(-1, 2)                                              # (N, 2)
    out = np.full_like(flat, np.nan)
    ok = np.all(np.isfinite(flat), axis=1)                                    # (N,)
    if model == "pinhole":
        # distortions is not used: the pinhole model has none
        out[ok, 0] = K[0, 0] * flat[ok, 0] + K[0, 2]                          # u = fx x + cx
        out[ok, 1] = K[1, 1] * flat[ok, 1] + K[1, 2]                          # v = fy y + cy
    elif ok.any():
        rays = np.concatenate([flat[ok], np.ones((ok.sum(), 1))], axis=1)     # (n, 3), z = 1
        pixels, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K,
                                      np.asarray(distortions, dtype=np.float64))
        out[ok] = pixels.reshape(-1, 2)
    return out.reshape(points.shape)


def undistort_points(points, intrinsic_matrix, distortions, model):
    """Pixel coordinates in the original image -> normalised image coordinates (OpenCV
    cv2.undistortPointsIter, with an explicit stopping rule and a round-trip check: ours,
    session 4a).

    'brown_conrady': OpenCV's iterative undistortion, stopped after UNDISTORT_MAX_ITERATIONS
    iterations or at UNDISTORT_TOLERANCE_PX. Each result is then distorted again with the
    forward model (distort_points); if it lands further than ROUND_TRIP_TOLERANCE_PX from its
    observed pixel, the iteration did not converge and the point becomes NaN.
    'pinhole': no distortion; x = (u - cx) / fx, y = (v - cy) / fy.

    points           : float (..., 2), pixel coordinates in the original image; NaN where missing
    intrinsic_matrix : float64 (3, 3), K, pixels; no skew
    distortions      : float64 (5,), k1, k2, p1, p2, k3 (OpenCV order); unused for 'pinhole'
    model            : 'brown_conrady' or 'pinhole' (as in calibration.json);
                       'kannala_brandt' raises NotImplementedError
    returns          : float64 (..., 2), normalised image coordinates; NaN in, NaN out; NaN where
                       the round trip fails
    """
    K = np.asarray(intrinsic_matrix, dtype=np.float64)
    _check_model(K, model)
    points = np.asarray(points, dtype=np.float64)
    flat = points.reshape(-1, 2)                                              # (N, 2) pixels
    out = np.full_like(flat, np.nan)
    ok = np.all(np.isfinite(flat), axis=1)                                    # (N,)
    if model == "pinhole":
        # distortions is not used: the pinhole model has none
        out[ok, 0] = (flat[ok, 0] - K[0, 2]) / K[0, 0]
        out[ok, 1] = (flat[ok, 1] - K[1, 2]) / K[1, 1]
    elif ok.any():
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                    UNDISTORT_MAX_ITERATIONS, UNDISTORT_TOLERANCE_PX)
        distortions = np.asarray(distortions, dtype=np.float64)
        normalised = cv2.undistortPointsIter(flat[ok].reshape(-1, 1, 2), K, distortions,
                                             None, None, criteria).reshape(-1, 2)          # (n, 2)
        back = distort_points(normalised, K, distortions, model)                           # (n, 2) px
        converged = np.linalg.norm(back - flat[ok], axis=1) <= ROUND_TRIP_TOLERANCE_PX     # (n,)
        out[ok] = np.where(converged[:, None], normalised, np.nan)
    return out.reshape(points.shape)


def normalised_projection_matrix(rotation_matrix, translation):
    """Projection matrix [R | t] of a camera, from world points to normalised image coordinates
    (Hartley & Zisserman 2004, sec. 6.1, with K = I).

    rotation_matrix : float (3, 3), R, world -> camera (x_cam = R @ X_world + t)
    translation     : float (3,), t, metres
    returns         : float64 (3, 4), [R | t]
    """
    R = np.asarray(rotation_matrix, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64).reshape(3, 1)
    return np.concatenate([R, t], axis=1)


def project_points(points_3d, projection_matrix):
    """Pinhole projection x = P X, dehomogenised (Hartley & Zisserman 2004, sec. 6.1).

    With P = [R | t] (normalised_projection_matrix) the result is in normalised image
    coordinates; with P = K [R | t] it would be in undistorted pixels. Points behind the camera
    are projected all the same (no check on the sign of the depth).

    points_3d         : float (..., 3), world points, metres; NaN where missing
    projection_matrix : float64 (3, 4), P
    returns           : float64 (..., 2), image coordinates in the units P gives; NaN in, NaN out
    """
    X = np.asarray(points_3d, dtype=np.float64)
    P = np.asarray(projection_matrix, dtype=np.float64)
    x = X @ P[:, :3].T + P[:, 3]                       # (..., 3) homogeneous image coordinates
    return x[..., :2] / x[..., 2:3]                    # (..., 2)


def focal_length(intrinsic_matrix):
    """Focal length of a camera, the mean of fx and fy (ours, session 4d): converts a distance in
    normalised image coordinates to pixels.

    intrinsic_matrix : float64 (3, 3), K, pixels; no skew
    returns          : float, pixels
    """
    K = np.asarray(intrinsic_matrix, dtype=np.float64)
    _check_no_skew(K)
    return float((K[0, 0] + K[1, 1]) / 2)
