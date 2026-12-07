"""calibration.json: camera intrinsics and extrinsics, keyed by camera ID.

kind "go2kin.calibration", schema_version "0.1". Camera parameter names follow
Caliscope (size, matrix, distortions, rotation, translation); the rest are ours.

Convention (OpenCV): x_cam = R(rotation) @ X_world + translation, where
`rotation` is a Rodrigues vector (rad), `translation` is in metres and
`size` is [width, height] in pixels.

Top-level fields (all required, no others): schema_version, kind, convention,
created_by, created_at, cameras, extrinsics_quality, board, provenance.
Per-camera fields (all required, no others): size, model, matrix, distortions,
estimated_coefficients, rotation, translation, quality, metadata.
`quality`, `metadata`, `extrinsics_quality`, `board` and `provenance` are JSON
objects whose contents are not validated.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from go2kin_core.formats._json import (
    DICT_SOURCE,
    SCHEMA_VERSION,
    check_camera_id,
    check_header,
    check_keys,
    check_number_list,
    check_object,
    check_string,
    fail,
    load_json,
    write_json_atomic,
)

KIND = "go2kin.calibration"
CONVENTION = (
    "OpenCV: x_cam = R(rotation) @ X_world + translation; rotation is a Rodrigues vector (rad); "
    "translation in metres; size = [width, height] px"
)

# Camera models and the distortion coefficients each one may estimate.
MODEL_COEFFICIENTS = {
    "brown_conrady": ("k1", "k2", "p1", "p2", "k3"),  # OpenCV order
    "pinhole": (),
    "kannala_brandt": ("k1", "k2", "k3", "k4"),
}
# Number of values in `distortions` for each model (pinhole keeps 5 zeros).
MODEL_N_DISTORTIONS = {"brown_conrady": 5, "pinhole": 5, "kannala_brandt": 4}

# Verifying that rotation matrices are indeed rotations: |det(R) - 1| <= tolerance, and ||R^T R - I|| <= tolerance. 
# Unitless, well above float64 round-off of a stored 3x3 matrix, far below any real non-rotation (session 1 spec).
ROTATION_TOLERANCE = 1e-6

_TOP_KEYS = ("schema_version", "kind", "convention", "created_by", "created_at",
             "cameras", "extrinsics_quality", "board", "provenance")
_CAMERA_KEYS = ("size", "model", "matrix", "distortions", "estimated_coefficients",
                "rotation", "translation", "quality", "metadata")


@dataclass(eq=False)
class Camera:
    """One camera's parameters. Arrays are float64.

    size                   : (width, height), pixels
    model                  : "brown_conrady", "pinhole" or "kannala_brandt"
    matrix                 : float64 (3, 3), intrinsic matrix K, pixels
    distortions            : float64 (5,) for brown_conrady/pinhole (k1, k2, p1, p2, k3), (4,) for kannala_brandt
    estimated_coefficients : names of the distortion coefficients that were fitted
    rotation               : float64 (3,), Rodrigues vector world -> camera, rad
    translation            : float64 (3,), world -> camera, metres
    quality, metadata      : free JSON objects
    """

    size: tuple
    model: str
    matrix: np.ndarray
    distortions: np.ndarray
    estimated_coefficients: list
    rotation: np.ndarray
    translation: np.ndarray
    quality: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __eq__(self, other):
        if not isinstance(other, Camera):
            return NotImplemented
        return (
            tuple(self.size) == tuple(other.size)
            and self.model == other.model
            and np.array_equal(self.matrix, other.matrix)
            and np.array_equal(self.distortions, other.distortions)
            and list(self.estimated_coefficients) == list(other.estimated_coefficients)
            and np.array_equal(self.rotation, other.rotation)
            and np.array_equal(self.translation, other.translation)
            and self.quality == other.quality
            and self.metadata == other.metadata
        )


@dataclass
class Calibration:
    """Contents of a calibration.json. `cameras` maps camera ID -> Camera."""

    cameras: dict
    created_by: str
    created_at: str
    extrinsics_quality: dict = field(default_factory=dict)
    board: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    convention: str = CONVENTION


def _camera_from_dict(c, source, prefix):
    check_object(c, source, prefix.rstrip("."))
    check_keys(c, _CAMERA_KEYS, source, prefix)

    size = c["size"]
    if (not isinstance(size, list) or len(size) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)):
        fail(source, prefix + "size", f"expected two positive integers [width, height], got {size!r}")

    matrix = c["matrix"]
    if not isinstance(matrix, list) or len(matrix) != 3:
        fail(source, prefix + "matrix", "expected a 3x3 list of numbers")
    rows = [check_number_list(row, 3, source, f"{prefix}matrix[{i}]") for i, row in enumerate(matrix)]
    if rows[2] != [0.0, 0.0, 1.0]:
        fail(source, prefix + "matrix", f"last row must be [0, 0, 1], got {matrix[2]!r}")
    if not (rows[0][0] > 0 and rows[1][1] > 0):
        fail(source, prefix + "matrix", "fx and fy must be positive")

    model = check_string(c["model"], source, prefix + "model")
    if model not in MODEL_COEFFICIENTS:
        fail(source, prefix + "model", f"unknown model {model!r} (allowed: {sorted(MODEL_COEFFICIENTS)})")

    n = MODEL_N_DISTORTIONS[model]
    distortions = check_number_list(c["distortions"], n, source, prefix + "distortions")

    coefficients = c["estimated_coefficients"]
    if not isinstance(coefficients, list) or not all(isinstance(v, str) for v in coefficients):
        fail(source, prefix + "estimated_coefficients", "expected a list of strings")
    allowed = MODEL_COEFFICIENTS[model]
    for name in coefficients:
        if name not in allowed:
            fail(source, prefix + "estimated_coefficients",
                 f"{name!r} is not a coefficient of model {model!r} (allowed: {list(allowed)})")
    if len(set(coefficients)) != len(coefficients):
        fail(source, prefix + "estimated_coefficients", "duplicate names")
    if model == "pinhole" and any(v != 0.0 for v in distortions):
        fail(source, prefix + "distortions", "pinhole model requires all distortions to be 0")

    rotation = check_number_list(c["rotation"], 3, source, prefix + "rotation")
    translation = check_number_list(c["translation"], 3, source, prefix + "translation")
    quality = check_object(c["quality"], source, prefix + "quality")
    metadata = check_object(c["metadata"], source, prefix + "metadata")

    return Camera(
        size=(size[0], size[1]),
        model=model,
        matrix=np.array(rows, dtype=np.float64),
        distortions=np.array(distortions, dtype=np.float64),
        estimated_coefficients=list(coefficients),
        rotation=np.array(rotation, dtype=np.float64),
        translation=np.array(translation, dtype=np.float64),
        quality=dict(quality),
        metadata=dict(metadata),
    )


def calibration_from_dict(d, source=DICT_SOURCE):
    """Validate a calibration dict and return a Calibration. Raises ValueError naming the field."""
    check_header(d, KIND, source)
    check_keys(d, _TOP_KEYS, source)
    convention = check_string(d["convention"], source, "convention")
    created_by = check_string(d["created_by"], source, "created_by")
    created_at = check_string(d["created_at"], source, "created_at")

    cameras_in = check_object(d["cameras"], source, "cameras")
    if not cameras_in:
        fail(source, "cameras", "at least one camera is required")
    cameras = {}
    for cam_id, c in cameras_in.items():
        check_camera_id(cam_id, source, f"cameras.{cam_id}")
        cameras[cam_id] = _camera_from_dict(c, source, f"cameras.{cam_id}.")

    return Calibration(
        cameras=cameras,
        created_by=created_by,
        created_at=created_at,
        extrinsics_quality=dict(check_object(d["extrinsics_quality"], source, "extrinsics_quality")),
        board=dict(check_object(d["board"], source, "board")),
        provenance=dict(check_object(d["provenance"], source, "provenance")),
        convention=convention,
    )


def calibration_to_dict(calibration):
    """Return the JSON-ready dict of a Calibration, keys in schema order."""
    cameras = {}
    for cam_id, cam in calibration.cameras.items():
        cameras[cam_id] = {
            "size": [int(cam.size[0]), int(cam.size[1])],
            "model": cam.model,
            "matrix": np.asarray(cam.matrix, dtype=np.float64).tolist(),
            "distortions": np.asarray(cam.distortions, dtype=np.float64).tolist(),
            "estimated_coefficients": list(cam.estimated_coefficients),
            "rotation": np.asarray(cam.rotation, dtype=np.float64).tolist(),
            "translation": np.asarray(cam.translation, dtype=np.float64).tolist(),
            "quality": dict(cam.quality),
            "metadata": dict(cam.metadata),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "convention": calibration.convention,
        "created_by": calibration.created_by,
        "created_at": calibration.created_at,
        "cameras": cameras,
        "extrinsics_quality": dict(calibration.extrinsics_quality),
        "board": dict(calibration.board),
        "provenance": dict(calibration.provenance),
    }


def read_calibration(path):
    """Read and validate a calibration.json file."""
    return calibration_from_dict(load_json(path), source=str(path))


def write_calibration(path, calibration):
    """Validate and write a Calibration to `path` atomically."""
    d = calibration_to_dict(calibration)
    calibration_from_dict(d, source=str(path))  # never write a file the reader would reject
    write_json_atomic(path, d)


def rotation_matrix(camera):
    """Rotation matrix R (world -> camera) of a camera, from its Rodrigues vector.

    camera  : Camera, with rotation float64 (3,), rad
    returns : float64 (3, 3), x_cam = R @ X_world + t
    """
    return Rotation.from_rotvec(np.asarray(camera.rotation, dtype=np.float64)).as_matrix()


def rotation_vector_from_matrix(R):
    """Rodrigues vector of a rotation matrix (scipy Rotation.as_rotvec).

    R       : float (3, 3), rotation matrix
    returns : float64 (3,), rotation vector, rad
    Raises ValueError if R is not a rotation: |det(R) - 1| > 1e-6 or ||R^T R - I|| > 1e-6.
    """
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"rotation matrix must be 3x3, got shape {R.shape}")
    if not np.all(np.isfinite(R)):
        raise ValueError("rotation matrix contains non-finite values")
    det_error = abs(np.linalg.det(R) - 1.0)
    orth_error = np.linalg.norm(R.T @ R - np.eye(3))
    if det_error > ROTATION_TOLERANCE or orth_error > ROTATION_TOLERANCE:
        raise ValueError(f"not a rotation matrix: |det - 1| = {det_error:.3g}, ||R^T R - I|| = {orth_error:.3g}")
    return Rotation.from_matrix(R).as_rotvec()
