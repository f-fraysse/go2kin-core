"""A synthetic scene for the ids tests: people as sets of 3D joints, seen by the four cameras of
synthetic_cameras through the forward camera model (project_points then distort_points), with scores.
"""

import numpy as np

from go2kin_core.methods.camera import undistort_points
from tests.methods.synthetic_cameras import square_cameras, world_to_pixels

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
