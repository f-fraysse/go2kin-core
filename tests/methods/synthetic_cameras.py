"""Synthetic cameras for the layer-1 tests: four cameras on a square looking at the centre.

World frame: metres, z up. Cameras follow OpenCV: x_cam = R @ X_world + t, x right, y down,
z forward. Images 1920 x 1080 px, focal length 1400 px, mild Brown-Conrady distortion.
"""

import numpy as np

from go2kin_core.methods.camera import distort_points, normalised_projection_matrix
from go2kin_core.methods.dlt import project_points

IMAGE_SIZE = (1920, 1080)          # width, height, pixels
FOCAL_PX = 1400.0
# Mild distortion, one set per camera: k1, k2, p1, p2, k3 (OpenCV order).
MILD_DISTORTIONS = np.array([
    [-0.12, 0.05, 0.0005, -0.0004, -0.01],
    [-0.08, 0.02, -0.0003, 0.0002, 0.0],
    [0.05, -0.02, 0.0004, 0.0006, 0.003],
    [-0.15, 0.08, 0.0, 0.0, -0.02],
])


def intrinsic_matrix(focal=FOCAL_PX, size=IMAGE_SIZE):
    """K, float64 (3, 3), principal point at the image centre, pixels."""
    return np.array([[focal, 0.0, size[0] / 2], [0.0, focal, size[1] / 2], [0.0, 0.0, 1.0]])


def look_at(centre, target, up=(0.0, 0.0, 1.0)):
    """R (3, 3), t (3,) of a camera at `centre` looking at `target` (metres), image y along -up."""
    centre, target = np.asarray(centre, float), np.asarray(target, float)
    forward = (target - centre) / np.linalg.norm(target - centre)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])         # rows: camera axes in world coordinates
    return R, -R @ centre


def square_cameras(radius=5.0, height=1.5, target=(0.0, 0.0, 1.0), focal=FOCAL_PX, distortions=MILD_DISTORTIONS):
    """Four cameras at the corners of a square around `target`, all looking at it.

    returns K (4, 3, 3) px, distortions (4, 5), R (4, 3, 3), t (4, 3) metres, P (4, 3, 4) = [R | t]
    """
    angles = np.deg2rad([45.0, 135.0, 225.0, 315.0])
    Rs, ts = [], []
    for a in angles:
        R, t = look_at((radius * np.cos(a), radius * np.sin(a), height), target)
        Rs.append(R)
        ts.append(t)
    Rs, ts = np.array(Rs), np.array(ts)
    K = np.repeat(intrinsic_matrix(focal)[None], 4, axis=0)
    P = np.array([normalised_projection_matrix(R, t) for R, t in zip(Rs, ts)])
    return K, np.array(distortions, dtype=np.float64), Rs, ts, P


def world_to_pixels(points_3d, K, distortions, P):
    """Pixels in the original (distorted) image of each camera.

    points_3d : (..., 3) metres; K (C, 3, 3); distortions (C, 5); P (C, 3, 4) = [R | t]
    returns   : float64 (C, ..., 2) pixels
    """
    return np.stack([distort_points(project_points(points_3d, P[c]), K[c], distortions[c], "brown_conrady")
                     for c in range(len(P))])
