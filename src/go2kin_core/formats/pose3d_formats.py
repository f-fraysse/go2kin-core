"""pose3d.h5: the 3D point of each person, common frame and keypoint (output of the pose3d stage).

kind "go2kin.pose3d", schema_version "0.1". Format page: docs/formats/pose3d.md.

    root attrs   kind, schema_version, cameras (C camera IDs, order of the camera axis, as in ids.h5),
                 keypoint_names (K strings, order of the keypoint axis, as in pose2d.h5),
                 fps (common frame rate, Hz)

    points        float32 (F, P, K, 3)  position in metres, world frame of calibration.json; NaN if missing
    score         float32 (F, P, K)     mean keypoint score of the cameras used; NaN if missing
    camera_state  uint8   (F, P, C, K)  0 = camera not available for this point, 1 = available, not used,
                                        2 = used
    residual      float32 (F, P, C, K)  distance from the point to camera c's ray (m), for every available
                                        camera, used or not; NaN otherwise

    F = frames of the common timeline (as in ids.h5), P = persons (the rows of ids.h5; may be 0),
    C = cameras, K = keypoints of the pose model.

The writer and the reader apply the same checks (validate_pose3d), so the writer never writes a
file the reader would reject.
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from go2kin_core.formats._json import CAMERA_ID_PATTERN, SCHEMA_VERSION
from go2kin_core.methods.pose3d_methods import AVAILABLE_NOT_USED, NOT_AVAILABLE, USED   # camera_state values

KIND = "go2kin.pose3d"
# Frames per HDF5 chunk and gzip level: as for pose2d.h5 (formats/pose2d_formats.py); they affect file
# size and access speed only, not values. Not benchmarked.
CHUNK_FRAMES = 256
GZIP_LEVEL = 4

# Dataset name -> dtype
DATASETS = {
    "points": np.float32,
    "score": np.float32,
    "camera_state": np.uint8,
    "residual": np.float32,
}
_ROOT_ATTRS = ("kind", "schema_version", "cameras", "keypoint_names", "fps")


@dataclass(eq=False)
class Pose3d:
    """Contents of a pose3d.h5 (arrays as in the comment block at the top).

    cameras        : list of C camera IDs, the order of the camera axis
    keypoint_names : list of K keypoint names, the order of the keypoint axis
    fps            : float, common frame rate, Hz
    """

    cameras: list
    keypoint_names: list
    fps: float
    points: np.ndarray
    score: np.ndarray
    camera_state: np.ndarray
    residual: np.ndarray

    @property
    def n_frames(self):
        """F, the length of the common timeline."""
        return int(self.points.shape[0])

    @property
    def n_persons(self):
        """P, the number of persons."""
        return int(self.points.shape[1])


def _fail(source, where, problem):
    raise ValueError(f"{source}: {where}: {problem}")


def _check_attrs(cameras, keypoint_names, fps, source):
    if not cameras:
        _fail(source, "cameras", "at least one camera is required")
    for cam_id in cameras:
        if not isinstance(cam_id, str) or not CAMERA_ID_PATTERN.match(cam_id):
            _fail(source, "cameras", f"camera ID {cam_id!r} does not match ^cam\\d{{2}}$")
    if len(set(cameras)) != len(cameras):
        _fail(source, "cameras", "duplicate camera IDs")
    if not keypoint_names or not all(isinstance(n, str) and n for n in keypoint_names):
        _fail(source, "keypoint_names", "expected a non-empty list of non-empty strings")
    if len(set(keypoint_names)) != len(keypoint_names):
        _fail(source, "keypoint_names", "duplicate names")
    if (isinstance(fps, bool) or not isinstance(fps, (float, int, np.floating, np.integer))
            or not np.isfinite(fps) or fps <= 0):
        _fail(source, "fps", f"expected a positive finite number, got {fps!r}")


def _check_shapes(arrays, C, K, source):
    """Dtypes and shapes; returns F, P."""
    for name, dtype in DATASETS.items():
        if arrays[name].dtype != dtype:
            _fail(source, name, f"expected dtype {np.dtype(dtype).name}, got {arrays[name].dtype.name}")
    points = arrays["points"]
    if points.ndim != 4 or points.shape[2:] != (K, 3):
        _fail(source, "points", f"expected shape (F, P, K={K}, 3), got {points.shape}")
    F, P = points.shape[:2]
    expected = {"score": (F, P, K), "camera_state": (F, P, C, K), "residual": (F, P, C, K)}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            _fail(source, name, f"expected shape {shape} (F={F}, P={P}, C={C}, K={K}), got {arrays[name].shape}")
    return F, P


def _first(mask):
    return tuple(int(i) for i in np.argwhere(mask)[0])


def _check_values(arrays, cameras, source):
    """The rules linking points, score, camera_state and residual."""
    points, score, state, residual = (arrays[name] for name in DATASETS)
    bad = (state != NOT_AVAILABLE) & (state != AVAILABLE_NOT_USED) & (state != USED)          # (F, P, C, K)
    if np.any(bad):
        f, p, c, k = _first(bad)
        _fail(source, "camera_state", f"frame {f}, person {p}, {cameras[c]}, keypoint {k}: "
                                      f"{int(state[f, p, c, k])} is not 0, 1 or 2")
    finite = np.isfinite(points)                                                              # (F, P, K, 3)
    solved = np.all(finite, axis=-1)                                                          # (F, P, K)
    bad = np.any(finite, axis=-1) & ~solved
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "points", f"frame {f}, person {p}, keypoint {k}: {points[f, p, k].tolist()} is neither "
                                "solved (three finite coordinates) nor missing (three NaN)")
    n_used = np.sum(state == USED, axis=2)                                                    # (F, P, K)
    bad = solved & (n_used < 2)
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "camera_state", f"frame {f}, person {p}, keypoint {k}: the point is solved but "
                                      f"{int(n_used[f, p, k])} camera(s) are in state 2 (at least 2 needed)")
    bad = ~solved & (n_used > 0)
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "camera_state", f"frame {f}, person {p}, keypoint {k}: the point is missing but "
                                      f"{int(n_used[f, p, k])} camera(s) are in state 2")
    bad = solved != np.isfinite(score)
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "score", f"frame {f}, person {p}, keypoint {k}: {float(score[f, p, k])}, but it must be "
                               "finite exactly where the point is solved and NaN elsewhere")
    bad = solved & ~(score > 0)
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "score", f"frame {f}, person {p}, keypoint {k}: {float(score[f, p, k])} is not above 0")
    expected = solved[:, :, None, :] & (state != NOT_AVAILABLE)                               # (F, P, C, K)
    bad = expected != np.isfinite(residual)
    if np.any(bad):
        f, p, c, k = _first(bad)
        _fail(source, "residual", f"frame {f}, person {p}, {cameras[c]}, keypoint {k}: "
                                  f"{float(residual[f, p, c, k])}, but it must be finite exactly where the point "
                                  "is solved and the camera's state is 1 or 2, and NaN elsewhere")
    bad = expected & (residual < 0)
    if np.any(bad):
        f, p, c, k = _first(bad)
        _fail(source, "residual", f"frame {f}, person {p}, {cameras[c]}, keypoint {k}: "
                                  f"{float(residual[f, p, c, k])} is negative")


def _arrays(pose3d):
    return {name: np.asarray(getattr(pose3d, name)) for name in DATASETS}


def _validate(cameras, keypoint_names, fps, arrays, source):
    cameras, keypoint_names = list(cameras), list(keypoint_names)
    _check_attrs(cameras, keypoint_names, fps, source)
    _check_shapes(arrays, len(cameras), len(keypoint_names), source)
    _check_values(arrays, cameras, source)


def validate_pose3d(pose3d, source="<Pose3d>"):
    """Check an in-memory Pose3d against the format; raises ValueError naming the dataset and the entry."""
    _validate(pose3d.cameras, pose3d.keypoint_names, pose3d.fps, _arrays(pose3d), source)


def write_pose3d(path, pose3d):
    """Validate and write a Pose3d to `path` atomically (temporary file in the same folder, then os.replace).

    Datasets are chunked along frames (256 frames) and gzip-compressed (level 4); zero-size
    datasets are stored contiguous and uncompressed.
    """
    path = Path(path)
    validate_pose3d(pose3d, source=str(path))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as f:
            f.attrs["kind"] = KIND
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["cameras"] = list(pose3d.cameras)
            f.attrs["keypoint_names"] = list(pose3d.keypoint_names)
            f.attrs["fps"] = float(pose3d.fps)
            for name, data in _arrays(pose3d).items():
                if data.size == 0:
                    f.create_dataset(name, data=data)
                else:
                    chunks = (min(CHUNK_FRAMES, data.shape[0]),) + data.shape[1:]
                    f.create_dataset(name, data=data, chunks=chunks, compression="gzip",
                                     compression_opts=GZIP_LEVEL)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _attr_string(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def read_pose3d(path):
    """Read and validate a pose3d.h5 file; returns a Pose3d. Raises ValueError naming the file and dataset."""
    path = Path(path)
    source = str(path)
    with h5py.File(path, "r") as f:
        for key in _ROOT_ATTRS:
            if key not in f.attrs:
                _fail(source, key, "missing root attribute")
        kind = _attr_string(f.attrs["kind"])
        if kind != KIND:
            _fail(source, "kind", f"expected {KIND!r}, got {kind!r}")
        version = _attr_string(f.attrs["schema_version"])
        if version != SCHEMA_VERSION:
            _fail(source, "schema_version", f"unknown version {version!r} (supported: {SCHEMA_VERSION!r})")
        cameras = [_attr_string(v) for v in np.atleast_1d(f.attrs["cameras"])]
        keypoint_names = [_attr_string(v) for v in np.atleast_1d(f.attrs["keypoint_names"])]
        fps = f.attrs["fps"]
        fps = float(fps) if isinstance(fps, (float, np.floating)) else fps
        missing = [name for name in DATASETS if name not in f]
        if missing:
            _fail(source, missing[0], "missing dataset")
        extra = sorted(set(f.keys()) - set(DATASETS))
        if extra:
            _fail(source, extra[0], "unknown dataset")
        arrays = {name: f[name][()] for name in DATASETS}
    _validate(cameras, keypoint_names, fps, arrays, source)
    return Pose3d(cameras=cameras, keypoint_names=keypoint_names, fps=fps, **arrays)
