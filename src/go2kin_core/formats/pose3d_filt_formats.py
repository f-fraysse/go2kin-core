"""pose3d_filt.h5: the gap-filled, low-pass filtered 3D points (output of the pose3d_filt stage).

kind "go2kin.pose3d_filt", schema_version "0.1". Format page: docs/formats/pose3d_filt.md.

    root attrs   kind, schema_version, keypoint_names (K strings, order of the keypoint axis, as in
                 pose3d.h5), fps (common frame rate, Hz)

    points  float32 (F, P, K, 3)  position in metres, world frame of calibration.json; NaN where state is 0
    state   uint8   (F, P, K)     0 = missing, 1 = measured (a point of pose3d.h5, filtered),
                                  2 = interpolated (a filled gap, filtered)

    F = frames of the common timeline, P = persons, K = keypoints: as in pose3d.h5 (P may be 0).

The writer and the reader apply the same checks (validate_pose3d_filt), so the writer never writes a
file the reader would reject. The format does not check the file against pose3d.h5.
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from go2kin_core.formats._json import SCHEMA_VERSION
from go2kin_core.methods.pose3d_filt_methods import INTERPOLATED, MEASURED, MISSING   # state values

KIND = "go2kin.pose3d_filt"
# Frames per HDF5 chunk and gzip level: as for pose2d.h5 and pose3d.h5; they affect file size and access
# speed only, not values. Not benchmarked.
CHUNK_FRAMES = 256
GZIP_LEVEL = 4

# Dataset name -> dtype
DATASETS = {
    "points": np.float32,
    "state": np.uint8,
}
_ROOT_ATTRS = ("kind", "schema_version", "keypoint_names", "fps")


@dataclass(eq=False)
class Pose3dFilt:
    """Contents of a pose3d_filt.h5 (arrays as in the comment block at the top).

    keypoint_names : list of K keypoint names, the order of the keypoint axis
    fps            : float, common frame rate, Hz
    """

    keypoint_names: list
    fps: float
    points: np.ndarray
    state: np.ndarray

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


def _check_attrs(keypoint_names, fps, source):
    if not keypoint_names or not all(isinstance(n, str) and n for n in keypoint_names):
        _fail(source, "keypoint_names", "expected a non-empty list of non-empty strings")
    if len(set(keypoint_names)) != len(keypoint_names):
        _fail(source, "keypoint_names", "duplicate names")
    if (isinstance(fps, bool) or not isinstance(fps, (float, int, np.floating, np.integer))
            or not np.isfinite(fps) or fps <= 0):
        _fail(source, "fps", f"expected a positive finite number, got {fps!r}")


def _check_shapes(arrays, K, source):
    for name, dtype in DATASETS.items():
        if arrays[name].dtype != dtype:
            _fail(source, name, f"expected dtype {np.dtype(dtype).name}, got {arrays[name].dtype.name}")
    points = arrays["points"]
    if points.ndim != 4 or points.shape[2:] != (K, 3):
        _fail(source, "points", f"expected shape (F, P, K={K}, 3), got {points.shape}")
    F, P = points.shape[:2]
    if arrays["state"].shape != (F, P, K):
        _fail(source, "state", f"expected shape {(F, P, K)} (F={F}, P={P}, K={K}), got {arrays['state'].shape}")


def _first(mask):
    return tuple(int(i) for i in np.argwhere(mask)[0])


def _check_values(arrays, source):
    """state holds 0, 1, 2; a point is all finite exactly where its state is 1 or 2, all NaN elsewhere."""
    points, state = arrays["points"], arrays["state"]
    bad = (state != MISSING) & (state != MEASURED) & (state != INTERPOLATED)                  # (F, P, K)
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "state", f"frame {f}, person {p}, keypoint {k}: {int(state[f, p, k])} is not 0, 1 or 2")
    finite = np.isfinite(points)                                                              # (F, P, K, 3)
    has_value = state != MISSING                                                              # (F, P, K)
    bad = has_value & ~np.all(finite, axis=-1)
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "points", f"frame {f}, person {p}, keypoint {k}: {points[f, p, k].tolist()} is not finite in "
                                f"all three coordinates, but its state is {int(state[f, p, k])}")
    bad = ~has_value & ~np.all(np.isnan(points), axis=-1)
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "points", f"frame {f}, person {p}, keypoint {k}: {points[f, p, k].tolist()} is not NaN in "
                                "all three coordinates, but its state is 0")


def _arrays(pose3d_filt):
    return {name: np.asarray(getattr(pose3d_filt, name)) for name in DATASETS}


def _validate(keypoint_names, fps, arrays, source):
    keypoint_names = list(keypoint_names)
    _check_attrs(keypoint_names, fps, source)
    _check_shapes(arrays, len(keypoint_names), source)
    _check_values(arrays, source)


def validate_pose3d_filt(pose3d_filt, source="<Pose3dFilt>"):
    """Check an in-memory Pose3dFilt against the format; raises ValueError naming the dataset and the entry."""
    _validate(pose3d_filt.keypoint_names, pose3d_filt.fps, _arrays(pose3d_filt), source)


def write_pose3d_filt(path, pose3d_filt):
    """Validate and write a Pose3dFilt to `path` atomically (temporary file in the same folder, then os.replace).

    Datasets are chunked along frames (256 frames) and gzip-compressed (level 4); zero-size
    datasets are stored contiguous and uncompressed.
    """
    path = Path(path)
    validate_pose3d_filt(pose3d_filt, source=str(path))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as f:
            f.attrs["kind"] = KIND
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["keypoint_names"] = list(pose3d_filt.keypoint_names)
            f.attrs["fps"] = float(pose3d_filt.fps)
            for name, data in _arrays(pose3d_filt).items():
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


def read_pose3d_filt(path):
    """Read and validate a pose3d_filt.h5 file; returns a Pose3dFilt. Raises ValueError naming the file and dataset."""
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
    _validate(keypoint_names, fps, arrays, source)
    return Pose3dFilt(keypoint_names=keypoint_names, fps=fps, **arrays)
