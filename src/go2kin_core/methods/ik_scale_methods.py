"""The scaling step's methods: keypoint-pair distances over a frame range, and one scale factor per
measurement of the kinematic binding (session 9e prompt; tested in scratch in session 9a).

1. Measure. For each pair of keypoints: the 3D distance between the two keypoints in every frame
   of the range where both have a value (state 1 or 2), then the mean and the standard deviation
   of that distance over those frames. The mean of the distances, not the distance between mean
   positions: session 9a found that OpenSim's ScaleTool averages the same way (its own factors
   equal these to 4.7e-6).
2. Model distances. The same pairs on the unscaled model in its default pose: pair_distances on
   the model's marker positions, one frame, every keypoint present.
3. Ratios and factors. A pair's ratio is measured / model. A measurement's factor is the mean of
   the ratios of its pairs that have at least one frame (left and right pooled this way).

Also the rotation between the calibration world (Z up) and OpenSim's ground (Y up), and back.

No frame selection, no outlier rule, no per-axis factors.
"""

import numpy as np

from go2kin_core.methods.pose3d_filt_methods import MISSING    # state value of a missing point


def pair_distances(points, state, pairs):
    """3D distance of each keypoint pair in each frame where both keypoints have a value (ours).

    points  : float (F, K, 3), metres, any Cartesian frame (one person over the frame range)
    state   : uint8 (F, K), 0 = missing, 1 = measured, 2 = interpolated (pose3d_filt states)
    pairs   : int (M, 2), keypoint indices (a, b) of each pair
    returns : float64 (F, M), metres; NaN where either keypoint of the pair has state 0
    """
    points = np.asarray(points, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=np.int64)
    a, b = pairs[:, 0], pairs[:, 1]                                          # (M,)
    distance = np.linalg.norm(points[:, a] - points[:, b], axis=-1)          # (F, M)
    both = (state[:, a] != MISSING) & (state[:, b] != MISSING)               # (F, M)
    return np.where(both, distance, np.nan)


def pair_distance_statistics(distances):
    """Frames used, mean and sample standard deviation of each pair's distance over the frames (ours;
    session 9a: ScaleTool averages the per-frame distances, not the positions).

    distances : float64 (F, M), metres, NaN = frame not used (pair_distances)
    returns   : frames_used int64 (M,), frames with a distance;
                mean float64 (M,), metres, NaN where frames_used is 0;
                sd float64 (M,), metres, n - 1 in the denominator (as session 9a), NaN where frames_used < 2
    """
    used = np.isfinite(distances)                                            # (F, M)
    n = used.sum(axis=0)                                                     # (M,)
    values = np.where(used, distances, 0.0)                                  # (F, M)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, values.sum(axis=0) / n, np.nan)               # (M,)
        squares = np.where(used, (distances - mean) ** 2, 0.0).sum(axis=0)   # (M,)
        sd = np.where(n > 1, np.sqrt(squares / (n - 1)), np.nan)             # (M,)
    return n.astype(np.int64), mean, sd


def scale_factors(measured, model, pair_measurement, n_measurements):
    """Ratio of each pair and factor of each measurement (ours; session 9e prompt, method step 4).

    A pair's ratio is measured / model. A measurement's factor is the mean of the ratios of its pairs
    that have a value; a pair with no frame (NaN) is left out.

    measured         : float64 (M,), metres, mean distance of each pair; NaN for a pair with no frame
    model            : float64 (M,), metres, the pair's distance on the unscaled model (> 0)
    pair_measurement : int (M,), index of the measurement each pair belongs to, in 0 .. n_measurements - 1
    n_measurements   : int, G
    returns          : ratio float64 (M,), dimensionless, NaN where measured is NaN;
                       factor float64 (G,), dimensionless, NaN for a measurement with no pair that has a value
    """
    ratio = np.asarray(measured, dtype=np.float64) / np.asarray(model, dtype=np.float64)   # (M,)
    pair_measurement = np.asarray(pair_measurement)
    factor = np.full(n_measurements, np.nan)
    for g in range(n_measurements):
        values = ratio[(pair_measurement == g) & np.isfinite(ratio)]          # this measurement's pairs with a value
        if values.size:
            factor[g] = values.mean()
    return ratio, factor


def world_to_opensim(points):
    """Calibration world (Z up) to OpenSim ground (Y up): (x, y, z) -> (x, z, -y) (session 9a).

    points  : float (..., 3), metres, world frame of calibration.json
    returns : float64 (..., 3), metres, OpenSim ground; NaN stays NaN
    """
    points = np.asarray(points, dtype=np.float64)
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def opensim_to_world(points):
    """OpenSim ground (Y up) to the calibration world (Z up): (X, Y, Z) -> (X, -Z, Y), the inverse of
    world_to_opensim (session 9a).

    points  : float (..., 3), metres, OpenSim ground
    returns : float64 (..., 3), metres, world frame of calibration.json; NaN stays NaN
    """
    points = np.asarray(points, dtype=np.float64)
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)
