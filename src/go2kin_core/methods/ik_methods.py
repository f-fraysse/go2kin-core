"""The ik stage's arithmetic: which frames are solved, the fit error, the frames near a coordinate limit,
body poses in the calibration world, and the cost of a person against a scaled model (session 9f prompt).

The solve itself is OpenSim's InverseKinematicsSolver, run by pipeline/ik_stage.py in a child process;
nothing here imports OpenSim.

1. Frames. A frame is solved for a person when every IK keypoint has a value (state 1 or 2 in
   pose3d_filt.h5). The solved frames are cut into runs of frames (consecutive frames); the solver
   assembles the first frame of each run from the model's default pose and tracks the others.
2. Fit error. Per frame, the RMS over the IK keypoints of the distance between the measured keypoint
   and the same keypoint on the solved model.
3. Limits. A coordinate value within a margin of either limit of its range.
4. Poses. A body's rotation and origin in OpenSim's ground (Y up) as a 4 x 4 matrix in the calibration
   world (Z up): the rotation of ik_scale_methods.opensim_to_world applied on the left.
5. Matching. The median over the frames of each keypoint pair's distance, against the pair's measured
   distance in a model's ik_scale.json: the RMS of the differences.
"""

import numpy as np

from go2kin_core.methods.ik_scale_methods import opensim_to_world
from go2kin_core.methods.pose3d_filt_methods import MISSING    # state value of a missing point


def solved_frames(state, ik_index):
    """Frames where every IK keypoint has a value (session 9f prompt, method step 3).

    state    : uint8 (F, K), pose3d_filt states of one person (0 = missing, 1 = measured, 2 = interpolated)
    ik_index : int (K_ik,), indices into the keypoint axis of the IK keypoints; the others (the head) never matter
    returns  : bool (F,), True where the frame is solved
    """
    ik_index = np.asarray(ik_index, dtype=np.int64)
    return np.all(np.asarray(state)[:, ik_index] != MISSING, axis=1)          # (F,)


def runs_of_frames(solved):
    """Runs of consecutive solved frames (ours).

    solved  : bool (F,)
    returns : int64 (R, 2), first and last frame of each run of frames, both included, in time order
    """
    solved = np.asarray(solved, dtype=bool)
    step = np.diff(np.concatenate([[0], solved.astype(np.int8), [0]]))       # (F + 1,): +1 at a start, -1 after an end
    first = np.flatnonzero(step == 1)                                         # (R,)
    last = np.flatnonzero(step == -1) - 1                                     # (R,)
    return np.stack([first, last], axis=1).astype(np.int64)                  # (R, 2)


def keypoint_errors(measured, model):
    """Distance of each keypoint to its place on the solved model, and the fit error per frame (session 9f
    prompt: the RMS over the IK keypoints of those distances).

    measured : float (F, K, 3), metres, keypoints of pose3d_filt.h5 (any frame of reference, same as model)
    model    : float (F, K, 3), metres, the same keypoints on the solved model; NaN for a keypoint not compared
    returns  : fit_error float64 (F,), metres, RMS over the keypoints with a finite distance, NaN where none;
               distance float64 (F, K), metres, NaN where either point is NaN
    """
    measured = np.asarray(measured, dtype=np.float64)
    model = np.asarray(model, dtype=np.float64)
    distance = np.linalg.norm(measured - model, axis=-1)                     # (F, K)
    finite = np.isfinite(distance)                                            # (F, K)
    n = finite.sum(axis=1)                                                    # (F,)
    squares = np.where(finite, distance, 0.0) ** 2                            # (F, K)
    with np.errstate(invalid="ignore", divide="ignore"):
        fit_error = np.where(n > 0, np.sqrt(squares.sum(axis=1) / n), np.nan)   # (F,)
    return fit_error, distance


def near_limit(values, lower, upper, margin):
    """Where a coordinate is within `margin` of either limit of its range (ours; session 9a: the solver
    approaches a limit without reaching it).

    values  : float (F, C), coordinate values, radians (or the coordinate's own unit)
    lower   : float (C,), lower limit of each coordinate's range, same unit
    upper   : float (C,), upper limit, same unit
    margin  : float, same unit
    returns : bool (F, C), True where value <= lower + margin or value >= upper - margin; False where NaN
    """
    values = np.asarray(values, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (values <= lower + margin) | (values >= upper - margin)       # (F, C); NaN compares False


def segment_pose_to_world(rotation, origin):
    """A body's pose in OpenSim's ground (Y up) as a homogeneous matrix in the calibration world (Z up)
    (ours: the axis change of ik_scale_methods.opensim_to_world, session 9a).

    With A the matrix of opensim_to_world, x_world = A x_ground and x_ground = R x_body + p, so
    x_world = (A R) x_body + A p.

    rotation : float (..., 3, 3), rotation of the body's frame in ground (x_ground = R x_body + p)
    origin   : float (..., 3), metres, origin p of the body's frame in ground
    returns  : float64 (..., 4, 4), [[A R, A p], [0 0 0 1]], metres, calibration world
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    columns = np.swapaxes(rotation, -1, -2)                                   # (..., 3, 3): row j = column j of R
    rotation_world = np.swapaxes(opensim_to_world(columns), -1, -2)           # (..., 3, 3): A R, column by column
    pose = np.zeros(rotation.shape[:-2] + (4, 4))
    pose[..., :3, :3] = rotation_world
    pose[..., :3, 3] = opensim_to_world(origin)                               # (..., 3): A p
    pose[..., 3, 3] = 1.0
    return pose


def pair_distance_medians(distances):
    """Median over the frames of each keypoint pair's distance (session 9f prompt, matching helper).

    distances : float (F, M), metres, NaN = frame not used (ik_scale_methods.pair_distances)
    returns   : float64 (M,), metres, NaN for a pair with no frame
    """
    distances = np.asarray(distances, dtype=np.float64)
    medians = np.full(distances.shape[1], np.nan)
    for m in range(distances.shape[1]):
        values = distances[np.isfinite(distances[:, m]), m]                   # frames with both keypoints
        if values.size:
            medians[m] = np.median(values)
    return medians


def model_match_cost(person_distances, model_distances):
    """Cost of a person against a scaled model (session 9f prompt, matching helper): the RMS over the pairs of
    the difference between the person's median pair distance and the pair's measured_m in the model's record.

    person_distances : float (M,), metres, pair_distance_medians of the person; NaN for a pair with no frame
    model_distances  : float (M,), metres, the same pairs' measured_m in the model's ik_scale.json; NaN if null
    returns          : float, metres, RMS over the pairs finite in both; NaN if there is none
    """
    difference = np.asarray(person_distances, np.float64) - np.asarray(model_distances, np.float64)   # (M,)
    difference = difference[np.isfinite(difference)]
    return float(np.sqrt(np.mean(difference ** 2))) if difference.size else float("nan")
