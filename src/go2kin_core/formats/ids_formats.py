"""ids.h5: which detection is which person, per common frame and camera (output of the ids stage).

kind "go2kin.ids", schema_version "0.1". Format page: docs/formats/ids.md.

    root attrs   kind, schema_version, cameras (C camera IDs, order of the camera axis),
                 fps (common frame rate, Hz)

    camera_frame  int32   (F, C)     frame of camera c (in its video and in pose2d.h5) at common
                                     frame f; -1 if that camera has no frame there
    ids           int32   (F, P, C)  index of person p's detection in camera c's frame
                                     camera_frame[f, c]; -1 if camera c does not see the person
    duplicate_of  int32   (F, C, D)  -1 = not marked; otherwise the index of the detection kept
                                     in its place
    n_pairs       int32   (F, P)     accepted camera pairs supporting the person; 0 if not seen
    pair_cost     float32 (F, P)     mean cost of those pairs (radians); NaN if not seen

    F = frames of the common timeline, P = persons (tracks; may be 0), C = cameras,
    D = the largest number of detections in any frame of any camera (may be 0).

Common frame 0 is the reference camera's first frame (sync.json); camera c's frame at common
frame f is f + shift[c] (methods/time.offsets_in_frames), so camera_frame[f, c] - f is the same
for every f where camera_frame is not -1. The writer and the reader apply the same checks
(validate_ids), so the writer never writes a file the reader would reject.
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from go2kin_core.formats._json import CAMERA_ID_PATTERN, SCHEMA_VERSION

KIND = "go2kin.ids"
# Frames per HDF5 chunk and gzip level: as for pose2d.h5 (formats/pose2d_formats.py); they affect file
# size and access speed only, not values. Not benchmarked.
CHUNK_FRAMES = 256
GZIP_LEVEL = 4

# Dataset name -> dtype
DATASETS = {
    "camera_frame": np.int32,
    "ids": np.int32,
    "duplicate_of": np.int32,
    "n_pairs": np.int32,
    "pair_cost": np.float32,
}
_ROOT_ATTRS = ("kind", "schema_version", "cameras", "fps")


@dataclass(eq=False)
class Ids:
    """Contents of an ids.h5 (arrays as in the comment block at the top).

    cameras : list of C camera IDs, the order of the camera axis
    fps     : float, common frame rate, Hz
    """

    cameras: list
    fps: float
    camera_frame: np.ndarray
    ids: np.ndarray
    duplicate_of: np.ndarray
    n_pairs: np.ndarray
    pair_cost: np.ndarray

    @property
    def n_frames(self):
        """F, the length of the common timeline."""
        return int(self.camera_frame.shape[0])

    @property
    def n_persons(self):
        """P, the number of persons (tracks)."""
        return int(self.ids.shape[1])


def _fail(source, where, problem):
    raise ValueError(f"{source}: {where}: {problem}")


def _check_attrs(cameras, fps, source):
    if not cameras:
        _fail(source, "cameras", "at least one camera is required")
    for cam_id in cameras:
        if not isinstance(cam_id, str) or not CAMERA_ID_PATTERN.match(cam_id):
            _fail(source, "cameras", f"camera ID {cam_id!r} does not match ^cam\\d{{2}}$")
    if len(set(cameras)) != len(cameras):
        _fail(source, "cameras", "duplicate camera IDs")
    if (isinstance(fps, bool) or not isinstance(fps, (float, int, np.floating, np.integer))
            or not np.isfinite(fps) or fps <= 0):
        _fail(source, "fps", f"expected a positive finite number, got {fps!r}")


def _check_shapes(arrays, C, source):
    """Dtypes and shapes; returns F, P, D."""
    for name, dtype in DATASETS.items():
        if arrays[name].dtype != dtype:
            _fail(source, name, f"expected dtype {np.dtype(dtype).name}, got {arrays[name].dtype.name}")
    camera_frame, ids, duplicate_of = arrays["camera_frame"], arrays["ids"], arrays["duplicate_of"]
    if camera_frame.ndim != 2 or camera_frame.shape[1] != C:
        _fail(source, "camera_frame", f"expected shape (F, C={C}), got {camera_frame.shape}")
    F = camera_frame.shape[0]
    if ids.ndim != 3 or ids.shape[0] != F or ids.shape[2] != C:
        _fail(source, "ids", f"expected shape (F={F}, P, C={C}), got {ids.shape}")
    P = ids.shape[1]
    if duplicate_of.ndim != 3 or duplicate_of.shape[:2] != (F, C):
        _fail(source, "duplicate_of", f"expected shape (F={F}, C={C}, D), got {duplicate_of.shape}")
    D = duplicate_of.shape[2]
    for name in ("n_pairs", "pair_cost"):
        if arrays[name].shape != (F, P):
            _fail(source, name, f"expected shape (F={F}, P={P}), got {arrays[name].shape}")
    return F, P, D


def _check_camera_frame(camera_frame, cameras, source):
    """-1 or a frame number; camera_frame[f, c] - f the same wherever it is not -1."""
    if np.any(camera_frame < -1):
        f, c = np.argwhere(camera_frame < -1)[0]
        _fail(source, "camera_frame", f"frame {f}, {cameras[c]}: {int(camera_frame[f, c])} is below -1")
    F = camera_frame.shape[0]
    for c, cam_id in enumerate(cameras):
        frames = np.nonzero(camera_frame[:, c] >= 0)[0]
        shift = camera_frame[frames, c].astype(np.int64) - frames                # (n,)
        if len(shift) and np.any(shift != shift[0]):
            f = int(frames[np.nonzero(shift != shift[0])[0][0]])
            _fail(source, "camera_frame", f"{cam_id}: frame {f} is {int(camera_frame[f, c])}, but camera "
                                          f"frames must increase by 1 per common frame (shift {int(shift[0])})")
    return F


def _check_detections(arrays, cameras, D, source):
    """The rules linking ids, duplicate_of and camera_frame."""
    camera_frame, ids, duplicate_of = arrays["camera_frame"], arrays["ids"], arrays["duplicate_of"]
    for name, a in (("ids", ids), ("duplicate_of", duplicate_of)):
        bad = (a < -1) | (a >= D)
        if np.any(bad):
            where = tuple(int(i) for i in np.argwhere(bad)[0])
            _fail(source, name, f"entry {where}: {int(a[where])} is not -1 or a detection index 0 .. D-1 (D={D})")
    no_frame = camera_frame == -1                                                  # (F, C)
    bad = no_frame[:, None, :] & (ids != -1)                                       # (F, P, C)
    if np.any(bad):
        f, p, c = np.argwhere(bad)[0]
        _fail(source, "ids", f"frame {f}, person {p}, {cameras[c]}: camera has no frame (camera_frame -1) "
                             f"but the person has detection {int(ids[f, p, c])}")
    bad = no_frame[:, :, None] & (duplicate_of != -1)                              # (F, C, D)
    if np.any(bad):
        f, c, d = np.argwhere(bad)[0]
        _fail(source, "duplicate_of", f"frame {f}, {cameras[c]}, detection {d}: camera has no frame "
                                      "(camera_frame -1) but the detection is marked")
    F, P, C = ids.shape
    for f in range(F):
        for c in range(C):
            used = ids[f, :, c][ids[f, :, c] >= 0]
            if len(np.unique(used)) != len(used):
                _fail(source, "ids", f"frame {f}, {cameras[c]}: a detection index appears for two persons")
            marked = np.nonzero(duplicate_of[f, c] >= 0)[0]
            for d in marked:
                target = int(duplicate_of[f, c, d])
                if target == d or duplicate_of[f, c, target] != -1:
                    _fail(source, "duplicate_of", f"frame {f}, {cameras[c]}, detection {d}: points to "
                                                  f"{target}, which is itself marked")
                if d in used:
                    _fail(source, "ids", f"frame {f}, {cameras[c]}: detection {d} is marked as a duplicate "
                                         "but is assigned to a person")


def _check_persons(arrays, source):
    """n_pairs and pair_cost against the persons seen; persons ordered by frames seen."""
    ids, n_pairs, pair_cost = arrays["ids"], arrays["n_pairs"], arrays["pair_cost"]
    seen = np.any(ids >= 0, axis=2)                                                # (F, P)
    bad = seen != (n_pairs > 0)
    if np.any(bad) or np.any(n_pairs < 0):
        f, p = np.argwhere(bad | (n_pairs < 0))[0]
        _fail(source, "n_pairs", f"frame {f}, person {p}: {int(n_pairs[f, p])}, but it must be 0 exactly "
                                 "where the person is not seen")
    bad = seen != ~np.isnan(pair_cost)
    if np.any(bad):
        f, p = np.argwhere(bad)[0]
        _fail(source, "pair_cost", f"frame {f}, person {p}: {float(pair_cost[f, p])}, but it must be NaN exactly "
                                   "where the person is not seen")
    bad = seen & ~(np.isfinite(pair_cost) & (pair_cost >= 0))
    if np.any(bad):
        f, p = np.argwhere(bad)[0]
        _fail(source, "pair_cost", f"frame {f}, person {p}: {float(pair_cost[f, p])} is not a finite cost >= 0")
    frames_seen = seen.sum(axis=0)                                                 # (P,)
    if np.any(np.diff(frames_seen) > 0):
        p = int(np.nonzero(np.diff(frames_seen) > 0)[0][0])
        _fail(source, "ids", f"persons must be ordered by frames seen, most first: person {p} is seen in "
                             f"{int(frames_seen[p])} frames, person {p + 1} in {int(frames_seen[p + 1])}")


def _arrays(ids):
    return {name: np.asarray(getattr(ids, name)) for name in DATASETS}


def _validate(cameras, fps, arrays, source):
    cameras = list(cameras)
    _check_attrs(cameras, fps, source)
    _, _, D = _check_shapes(arrays, len(cameras), source)
    _check_camera_frame(arrays["camera_frame"], cameras, source)
    _check_detections(arrays, cameras, D, source)
    _check_persons(arrays, source)


def validate_ids(ids, source="<Ids>"):
    """Check an in-memory Ids against the format; raises ValueError naming the dataset and the entry."""
    _validate(ids.cameras, ids.fps, _arrays(ids), source)


def write_ids(path, ids):
    """Validate and write an Ids to `path` atomically (temporary file in the same folder, then os.replace).

    Datasets are chunked along frames (256 frames) and gzip-compressed (level 4); zero-size
    datasets are stored contiguous and uncompressed.
    """
    path = Path(path)
    validate_ids(ids, source=str(path))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as f:
            f.attrs["kind"] = KIND
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["cameras"] = list(ids.cameras)
            f.attrs["fps"] = float(ids.fps)
            for name, data in _arrays(ids).items():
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


def read_ids(path):
    """Read and validate an ids.h5 file; returns an Ids. Raises ValueError naming the file and dataset."""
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
        fps = f.attrs["fps"]
        fps = float(fps) if isinstance(fps, (float, np.floating)) else fps
        missing = [name for name in DATASETS if name not in f]
        if missing:
            _fail(source, missing[0], "missing dataset")
        extra = sorted(set(f.keys()) - set(DATASETS))
        if extra:
            _fail(source, extra[0], "unknown dataset")
        arrays = {name: f[name][()] for name in DATASETS}
    _validate(cameras, fps, arrays, source)
    return Ids(cameras=cameras, fps=fps, **arrays)
