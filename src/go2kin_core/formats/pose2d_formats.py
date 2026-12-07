"""pose2d.h5: every person detection and its 2D keypoints, per camera and frame (output of the pose2d stage).

kind "go2kin.pose2d", schema_version "0.1". Format page: docs/formats/pose2d.md.
One HDF5 group per camera ID.

    root attrs   kind, schema_version, keypoint_set, keypoint_names (K strings),
                 coordinates, cameras (camera IDs, one group each)
    <cam> attrs  image_size [width, height] px, fps (Hz, video header), n_frames (= F),
                 video_sha256, video_file (file name, no folder)

    n_detections     int32   (F,)         detections in frame f; slots 0 .. n-1 are filled
    keypoints        float32 (F, D, K, 2) x, y, pixels, original image
    keypoint_scores  float32 (F, D, K)    pose model confidence, as returned
    bboxes           float32 (F, D, 4)    box the pose model ran in: x1, y1, x2, y2, pixels
    bbox_scores      float32 (F, D)       detector confidence (NaN in this version)
    bbox_source      int8    (F, D)       1 = detector, 0 = propagated from the previous frame

    F = that camera's frame count,
    D = the largest number of detections in ANY of its frames (may be 0),
    K = number of keypoints.

Empty slots (index >= n_detections[f]) are NaN, and -1 in bbox_source.

A keypoint with score <= 0 has NaN coordinates: the caller
masks them before writing (rtmlib marks them with an invented location), and
both the writer and the reader reject a file that breaks this rule.

Note about D: this is our choice; padding makes the arrays have fixed shape, which is easier to read and reason through.
Gzip compresses the NaN padding anyway, so it costs little disk space.
The other option is: each frame f stores only its own detections. But then every read has to go through offsets.
"""

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from go2kin_core.formats._json import CAMERA_ID_PATTERN, SCHEMA_VERSION

KIND = "go2kin.pose2d"
COORDINATES = "pixels, original image, origin top-left, x right, y down"
# Frames per HDF5 chunk; affects file size and access speed only, not values (pose2d format page, notes).
# We use 256 based on h5py recommendations: "Chunked storage" 10 KiB - 1 MiB chunks
# 256 frames of HALPE_26 keypoints (K = 26) is ~52 KiB x D detections, so under 1 MiB as long as <20 detections per frame. Not benchmarked.
CHUNK_FRAMES = 256
# gzip level 1-9; affects file size and write time only, not values (pose2d format page, notes).
GZIP_LEVEL = 4

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
# Dataset name -> (dtype, shape after the frame axis, given D and K)
DATASETS = {
    "n_detections": (np.int32, lambda D, K: ()),
    "keypoints": (np.float32, lambda D, K: (D, K, 2)),
    "keypoint_scores": (np.float32, lambda D, K: (D, K)),
    "bboxes": (np.float32, lambda D, K: (D, 4)),
    "bbox_scores": (np.float32, lambda D, K: (D,)),
    "bbox_source": (np.int8, lambda D, K: (D,)),
}
_ROOT_ATTRS = ("kind", "schema_version", "keypoint_set", "keypoint_names", "coordinates", "cameras")
_CAMERA_ATTRS = ("image_size", "fps", "n_frames", "video_sha256", "video_file")


@dataclass(eq=False)
class Pose2dCamera:
    """One camera's detections and keypoints (arrays as in the comment block at the top).

    image_size   : (width, height), pixels
    fps          : float, Hz, from the video header
    video_sha256 : SHA-256 of the video, lower-case hex
    video_file   : the video's file name, no folder
    n_frames     : F, the length of the frame axis (derived)
    """

    n_detections: np.ndarray
    keypoints: np.ndarray
    keypoint_scores: np.ndarray
    bboxes: np.ndarray
    bbox_scores: np.ndarray
    bbox_source: np.ndarray
    image_size: tuple
    fps: float
    video_sha256: str
    video_file: str

    @property
    def n_frames(self):
        return int(self.n_detections.shape[0])

    @property
    def max_detections(self):
        """D, the size of the detection axis."""
        return int(self.keypoints.shape[1])


@dataclass(eq=False)
class Pose2d:
    """Contents of a pose2d.h5. `cameras` maps camera ID -> Pose2dCamera."""

    keypoint_set: str
    keypoint_names: list
    cameras: dict


def _fail(source, where, problem):
    raise ValueError(f"{source}: {where}: {problem}")


def _check_root(keypoint_set, keypoint_names, camera_ids, source):
    if not isinstance(keypoint_set, str) or not keypoint_set:
        _fail(source, "keypoint_set", "expected a non-empty string")
    if not keypoint_names or not all(isinstance(n, str) for n in keypoint_names):
        _fail(source, "keypoint_names", "expected a non-empty list of strings")
    if len(set(keypoint_names)) != len(keypoint_names):
        _fail(source, "keypoint_names", "duplicate names")
    if not camera_ids:
        _fail(source, "cameras", "at least one camera is required")
    for cam_id in camera_ids:
        if not isinstance(cam_id, str) or not CAMERA_ID_PATTERN.match(cam_id):
            _fail(source, "cameras", f"camera ID {cam_id!r} does not match ^cam\\d{{2}}$")
    if len(set(camera_ids)) != len(camera_ids):
        _fail(source, "cameras", "duplicate camera IDs")


def _check_camera_attrs(cam_id, image_size, fps, video_sha256, video_file, source):
    size = list(image_size)
    if len(size) != 2 or not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v > 0
                                 for v in size):
        _fail(source, f"{cam_id}/image_size", f"expected two positive integers [width, height], got {image_size!r}")
    if not isinstance(fps, (float, int, np.floating, np.integer)) or not np.isfinite(fps) or fps <= 0:
        _fail(source, f"{cam_id}/fps", f"expected a positive finite number, got {fps!r}")
    if not isinstance(video_sha256, str) or not SHA256_PATTERN.match(video_sha256):
        _fail(source, f"{cam_id}/video_sha256", "expected 64 lower-case hexadecimal characters")
    if not isinstance(video_file, str) or not video_file or "/" in video_file or "\\" in video_file:
        _fail(source, f"{cam_id}/video_file", f"expected a file name without folder, got {video_file!r}")


def _check_arrays(cam_id, arrays, K, source):
    """Check dtypes, shapes, n_detections range, empty slots and the low-score rule.

    arrays : dict dataset name -> np.ndarray (all six datasets)
    K      : number of keypoints (length of keypoint_names)
    """
    n = arrays["n_detections"]
    if n.ndim != 1:
        _fail(source, f"{cam_id}/n_detections", f"expected shape (F,), got {n.shape}")
    F = n.shape[0]
    kp = arrays["keypoints"]
    if kp.ndim != 4:
        _fail(source, f"{cam_id}/keypoints", f"expected shape (F, D, K, 2), got {kp.shape}")
    D = kp.shape[1]
    for name, (dtype, tail) in DATASETS.items():
        a = arrays[name]
        if a.dtype != dtype:
            _fail(source, f"{cam_id}/{name}", f"expected dtype {np.dtype(dtype).name}, got {a.dtype.name}")
        expected = (F,) + tail(D, K)
        if a.shape != expected:
            _fail(source, f"{cam_id}/{name}", f"expected shape {expected} (F={F}, D={D}, K={K}), got {a.shape}")

    if np.any(n < 0) or np.any(n > D):
        f = int(np.flatnonzero((n < 0) | (n > D))[0])
        _fail(source, f"{cam_id}/n_detections", f"frame {f}: {int(n[f])} is outside 0 .. D={D}")

    filled = np.arange(D)[None, :] < n[:, None]                       # (F, D)
    empty = ~filled
    for name in ("keypoints", "keypoint_scores", "bboxes", "bbox_scores"):
        a = arrays[name]
        values = a.reshape(F, D, int(np.prod(a.shape[2:])))              # (F, D, values per slot)
        bad = empty & ~np.all(np.isnan(values), axis=2)                   # (F, D)
        if np.any(bad):
            f, d = np.argwhere(bad)[0]
            _fail(source, f"{cam_id}/{name}", f"frame {f}, slot {d}: empty slot (n_detections={int(n[f])}) is not NaN")
    source_flags = arrays["bbox_source"]
    bad = empty & (source_flags != -1)
    if np.any(bad):
        f, d = np.argwhere(bad)[0]
        _fail(source, f"{cam_id}/bbox_source", f"frame {f}, slot {d}: empty slot is {int(source_flags[f, d])}, not -1")
    bad = filled & (source_flags != 0) & (source_flags != 1)
    if np.any(bad):
        f, d = np.argwhere(bad)[0]
        _fail(source, f"{cam_id}/bbox_source", f"frame {f}, slot {d}: filled slot is {int(source_flags[f, d])}, not 0 or 1")

    low = filled[:, :, None] & (arrays["keypoint_scores"] <= 0)       # (F, D, K)
    bad = low & ~np.all(np.isnan(kp), axis=3)
    if np.any(bad):
        f, d, k = np.argwhere(bad)[0]
        _fail(source, f"{cam_id}/keypoints",
              f"frame {f}, slot {d}, keypoint {k}: score {arrays['keypoint_scores'][f, d, k]!r} <= 0 "
              "but coordinates are not NaN")


def _camera_arrays(cam):
    return {name: np.asarray(getattr(cam, name)) for name in DATASETS}


def validate_pose2d(pose2d, source="<Pose2d>"):
    """Check an in-memory Pose2d against the format; raises ValueError naming the camera and dataset."""
    names = list(pose2d.keypoint_names)
    _check_root(pose2d.keypoint_set, names, list(pose2d.cameras), source)
    for cam_id, cam in pose2d.cameras.items():
        _check_camera_attrs(cam_id, cam.image_size, cam.fps, cam.video_sha256, cam.video_file, source)
        _check_arrays(cam_id, _camera_arrays(cam), len(names), source)


def write_pose2d(path, pose2d):
    """Validate and write a Pose2d to `path` atomically (temporary file in the same folder, then os.replace).

    Datasets are chunked along frames (256 frames) and gzip-compressed (level 4);
    zero-size datasets (F = 0 or D = 0) are stored contiguous and uncompressed.
    Nothing is masked or converted here: see the module docstring.
    """
    path = Path(path)
    validate_pose2d(pose2d, source=str(path))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as f:
            f.attrs["kind"] = KIND
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["keypoint_set"] = pose2d.keypoint_set
            f.attrs["keypoint_names"] = list(pose2d.keypoint_names)
            f.attrs["coordinates"] = COORDINATES
            f.attrs["cameras"] = list(pose2d.cameras)
            for cam_id, cam in pose2d.cameras.items():
                g = f.create_group(cam_id)
                g.attrs["image_size"] = np.array(cam.image_size, dtype=np.int64)
                g.attrs["fps"] = float(cam.fps)
                g.attrs["n_frames"] = cam.n_frames
                g.attrs["video_sha256"] = cam.video_sha256
                g.attrs["video_file"] = cam.video_file
                for name, data in _camera_arrays(cam).items():
                    if data.size == 0:
                        g.create_dataset(name, data=data)
                    else:
                        chunks = (min(CHUNK_FRAMES, data.shape[0]),) + data.shape[1:]
                        g.create_dataset(name, data=data, chunks=chunks,
                                         compression="gzip", compression_opts=GZIP_LEVEL)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _attr_strings(value):
    """An HDF5 attribute holding a list of strings, as a list of str."""
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.atleast_1d(value)]


def _attr_string(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def read_pose2d(path):
    """Read and validate a pose2d.h5 file; returns a Pose2d. Raises ValueError naming file, camera and dataset."""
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
        coordinates = _attr_string(f.attrs["coordinates"])
        if coordinates != COORDINATES:
            _fail(source, "coordinates", f"expected {COORDINATES!r}, got {coordinates!r}")
        keypoint_set = _attr_string(f.attrs["keypoint_set"])
        names = _attr_strings(f.attrs["keypoint_names"])
        camera_ids = _attr_strings(f.attrs["cameras"])
        _check_root(keypoint_set, names, camera_ids, source)
        if set(f.keys()) != set(camera_ids):
            _fail(source, "cameras", f"attribute lists {sorted(camera_ids)} but the file has groups {sorted(f.keys())}")

        cameras = {}
        for cam_id in camera_ids:
            g = f[cam_id]
            for key in _CAMERA_ATTRS:
                if key not in g.attrs:
                    _fail(source, f"{cam_id}/{key}", "missing camera attribute")
            missing = [name for name in DATASETS if name not in g]
            if missing:
                _fail(source, f"{cam_id}/{missing[0]}", "missing dataset")
            extra = sorted(set(g.keys()) - set(DATASETS))
            if extra:
                _fail(source, f"{cam_id}/{extra[0]}", "unknown dataset")
            arrays = {name: g[name][()] for name in DATASETS}
            image_size = tuple(int(v) for v in np.atleast_1d(g.attrs["image_size"]))
            fps = float(g.attrs["fps"])
            video_sha256 = _attr_string(g.attrs["video_sha256"])
            video_file = _attr_string(g.attrs["video_file"])
            _check_camera_attrs(cam_id, image_size, fps, video_sha256, video_file, source)
            _check_arrays(cam_id, arrays, len(names), source)
            n_frames = int(g.attrs["n_frames"])
            if n_frames != arrays["n_detections"].shape[0]:
                _fail(source, f"{cam_id}/n_frames", f"attribute is {n_frames} but the datasets have "
                                                    f"{arrays['n_detections'].shape[0]} frames")
            cameras[cam_id] = Pose2dCamera(image_size=image_size, fps=fps, video_sha256=video_sha256,
                                           video_file=video_file, **arrays)
    return Pose2d(keypoint_set=keypoint_set, keypoint_names=names, cameras=cameras)
