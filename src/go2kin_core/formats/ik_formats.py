"""ik.h5: the joint kinematics of the ik stage, and the OpenSim motion files written beside it.

kind "go2kin.ik", schema_version "0.1". Format page: docs/formats/ik.md.

    root attrs  kind, schema_version, fps (common frame rate, Hz), kinematic_binding (name of the binding),
                keypoint_names (K strings, the keypoint axis, as in pose3d_filt.h5),
                coordinate_names (C strings, the model's order), coordinate_kinds (C strings: "rotation",
                "translation" or "coupled"), body_names (B strings, the model's order)

    solved           uint8   (F, P)          1 where the frame was solved for the person, else 0
    coordinates      float32 (F, P, C)       the model's generalised coordinates: radians, metres, or as the model
                                             defines a coupled coordinate; NaN where solved is 0
    segment_poses    float32 (F, P, B, 4, 4) pose of each body's frame in the calibration world (Z up):
                                             x_world = R x_body + origin, metres; NaN where solved is 0
    model_keypoints  float32 (F, P, K, 3)    each IK keypoint's marker on the solved model, calibration world,
                                             metres; NaN where solved is 0 and always for keypoints without a task
    keypoint_used    uint8   (F, P, K)       1 where the keypoint entered that frame's solve, else 0

    F, P and K as in pose3d_filt.h5 (P may be 0).

The writer and the reader apply the same checks (validate_ik), so the writer never writes a file the
reader would reject. The format does not check the file against pose3d_filt.h5.

The motion file (write_ik_mot, read_ik_mot) is OpenSim's .mot as its IK tool writes it (session 9a):
rotational coordinates in degrees, translations in metres, coupled coordinates in radians, a header
saying inDegrees=yes, one row per solved frame, time = frame / fps. It exists only to open a run in the
OpenSim GUI; nothing in the core reads it.
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from go2kin_core.formats._json import SCHEMA_VERSION

KIND = "go2kin.ik"
COORDINATE_KINDS = ("rotation", "translation", "coupled")
# Unitless: largest |R^T R - I| entry allowed for a pose's rotation; float32 storage gives about 1e-7, so 1e-4
# (session 9f prompt) refuses only a matrix that is not a rotation.
ORTHONORMAL_TOLERANCE = 1e-4
# Frames per HDF5 chunk and gzip level: as for the other files; they affect file size and access speed only.
CHUNK_FRAMES = 256
GZIP_LEVEL = 4

# Dataset name -> dtype
DATASETS = {
    "solved": np.uint8,
    "coordinates": np.float32,
    "segment_poses": np.float32,
    "model_keypoints": np.float32,
    "keypoint_used": np.uint8,
}
_NAME_ATTRS = ("keypoint_names", "coordinate_names", "coordinate_kinds", "body_names")
_ROOT_ATTRS = ("kind", "schema_version", "fps", "kinematic_binding") + _NAME_ATTRS


@dataclass(eq=False)
class Ik:
    """Contents of an ik.h5 (arrays as in the comment block at the top).

    kinematic_binding : str, name of the kinematic binding
    keypoint_names    : list of K names, the keypoint axis (as in pose3d_filt.h5)
    coordinate_names  : list of C names, in the model's order
    coordinate_kinds  : list of C strings, "rotation", "translation" or "coupled"
    body_names        : list of B names, in the model's order
    fps               : float, common frame rate, Hz
    """

    kinematic_binding: str
    keypoint_names: list
    coordinate_names: list
    coordinate_kinds: list
    body_names: list
    fps: float
    solved: np.ndarray
    coordinates: np.ndarray
    segment_poses: np.ndarray
    model_keypoints: np.ndarray
    keypoint_used: np.ndarray

    @property
    def n_frames(self):
        """F, the length of the common timeline."""
        return int(self.solved.shape[0])

    @property
    def n_persons(self):
        """P, the number of person rows."""
        return int(self.solved.shape[1])


def _fail(source, where, problem):
    raise ValueError(f"{source}: {where}: {problem}")


def _first(mask):
    return tuple(int(i) for i in np.argwhere(mask)[0])


def _check_attrs(ik, source):
    if not isinstance(ik.kinematic_binding, str) or not ik.kinematic_binding:
        _fail(source, "kinematic_binding", f"expected a non-empty string, got {ik.kinematic_binding!r}")
    for name in _NAME_ATTRS:
        names = list(getattr(ik, name))
        if not names or not all(isinstance(n, str) and n for n in names):
            _fail(source, name, "expected a non-empty list of non-empty strings")
        if name != "coordinate_kinds" and len(set(names)) != len(names):
            _fail(source, name, "repeated names")
    for c, kind in enumerate(ik.coordinate_kinds):
        if kind not in COORDINATE_KINDS:
            _fail(source, "coordinate_kinds", f"entry {c} ({ik.coordinate_names[c] if c < len(ik.coordinate_names) else c}): "
                                              f"{kind!r} is not one of {list(COORDINATE_KINDS)}")
    if len(ik.coordinate_kinds) != len(ik.coordinate_names):
        _fail(source, "coordinate_kinds", f"{len(ik.coordinate_kinds)} kinds for {len(ik.coordinate_names)} coordinates")
    fps = ik.fps
    if (isinstance(fps, bool) or not isinstance(fps, (float, int, np.floating, np.integer))
            or not np.isfinite(fps) or fps <= 0):
        _fail(source, "fps", f"expected a positive finite number, got {fps!r}")


def _check_shapes(arrays, K, C, B, source):
    for name, dtype in DATASETS.items():
        if arrays[name].dtype != dtype:
            _fail(source, name, f"expected dtype {np.dtype(dtype).name}, got {arrays[name].dtype.name}")
    solved = arrays["solved"]
    if solved.ndim != 2:
        _fail(source, "solved", f"expected shape (F, P), got {solved.shape}")
    F, P = solved.shape
    expected = {"coordinates": (F, P, C), "segment_poses": (F, P, B, 4, 4), "model_keypoints": (F, P, K, 3),
                "keypoint_used": (F, P, K)}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            _fail(source, name, f"expected shape {shape} (F={F}, P={P}, K={K}, C={C}, B={B}), got {arrays[name].shape}")


def _check_flags(arrays, source):
    for name in ("solved", "keypoint_used"):
        bad = (arrays[name] != 0) & (arrays[name] != 1)
        if np.any(bad):
            _fail(source, name, f"entry {_first(bad)}: {int(arrays[name][bad][0])} is not 0 or 1")


def _check_finite_where_solved(values, solved, name, what, source):
    """values (F, P, ...): all finite where solved, all NaN where not."""
    axes = tuple(range(2, values.ndim))
    finite = np.all(np.isfinite(values), axis=axes)                            # (F, P)
    nan = np.all(np.isnan(values), axis=axes)                                  # (F, P)
    bad = solved & ~finite
    if np.any(bad):
        f, p = _first(bad)
        _fail(source, name, f"frame {f}, person {p}: {what} not all finite, but the frame is solved")
    bad = ~solved & ~nan
    if np.any(bad):
        f, p = _first(bad)
        _fail(source, name, f"frame {f}, person {p}: {what} not all NaN, but the frame is not solved")


def _check_poses(poses, solved, body_names, source):
    p_solved = poses[solved]                                                   # (N, B, 4, 4)
    last_row = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    bad = np.any(p_solved[..., 3, :] != last_row, axis=-1)                     # (N, B)
    if np.any(bad):
        n, b = _first(bad)
        f, p = np.argwhere(solved)[n]
        _fail(source, "segment_poses", f"frame {f}, person {p}, body {body_names[b]}: last row "
                                       f"{p_solved[n, b, 3].tolist()} is not (0, 0, 0, 1)")
    R = p_solved[..., :3, :3].astype(np.float64)                               # (N, B, 3, 3)
    error = np.abs(np.swapaxes(R, -1, -2) @ R - np.eye(3)).max(axis=(-1, -2)) if R.size else np.zeros((0, 0))
    bad = error > ORTHONORMAL_TOLERANCE                                        # (N, B)
    if np.any(bad):
        n, b = _first(bad)
        f, p = np.argwhere(solved)[n]
        _fail(source, "segment_poses", f"frame {f}, person {p}, body {body_names[b]}: rotation not orthonormal "
                                       f"(largest |R^T R - I| {error[n, b]:.3g} > {ORTHONORMAL_TOLERANCE})")


def _check_keypoints(arrays, solved, keypoint_names, source):
    """model_keypoints: per point all finite or all NaN; NaN where not solved; per keypoint, finite at every solved
    (frame, person) or at none. keypoint_used: 1 only where the keypoint has a place on the solved model."""
    points = arrays["model_keypoints"]                                         # (F, P, K, 3)
    finite = np.all(np.isfinite(points), axis=-1)                              # (F, P, K)
    nan = np.all(np.isnan(points), axis=-1)
    bad = ~finite & ~nan
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "model_keypoints", f"frame {f}, person {p}, keypoint {keypoint_names[k]}: "
                                         f"{points[f, p, k].tolist()} is partly NaN")
    bad = finite & ~solved[..., None]
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "model_keypoints", f"frame {f}, person {p}, keypoint {keypoint_names[k]}: has a value, but "
                                         "the frame is not solved")
    if np.any(solved):
        at_solved = finite[solved]                                             # (N, K)
        mixed = np.any(at_solved, axis=0) & ~np.all(at_solved, axis=0)         # (K,)
        if np.any(mixed):
            k = int(np.flatnonzero(mixed)[0])
            _fail(source, "model_keypoints", f"keypoint {keypoint_names[k]}: has a value on some solved frames and "
                                             "not on others (a keypoint has a task on every solved frame or on none)")
    bad = (arrays["keypoint_used"] == 1) & ~finite
    if np.any(bad):
        f, p, k = _first(bad)
        _fail(source, "keypoint_used", f"frame {f}, person {p}, keypoint {keypoint_names[k]}: 1, but the frame is "
                                       "not solved or the keypoint has no place on the model")


def _arrays(ik):
    return {name: np.asarray(getattr(ik, name)) for name in DATASETS}


def validate_ik(ik, source="<Ik>"):
    """Check an in-memory Ik against the format; raises ValueError naming the dataset and the entry."""
    _check_attrs(ik, source)
    arrays = _arrays(ik)
    _check_shapes(arrays, len(ik.keypoint_names), len(ik.coordinate_names), len(ik.body_names), source)
    _check_flags(arrays, source)
    solved = arrays["solved"] == 1                                             # (F, P)
    _check_finite_where_solved(arrays["coordinates"], solved, "coordinates", "coordinates", source)
    _check_finite_where_solved(arrays["segment_poses"], solved, "segment_poses", "poses", source)
    _check_poses(arrays["segment_poses"], solved, list(ik.body_names), source)
    _check_keypoints(arrays, solved, list(ik.keypoint_names), source)


def write_ik(path, ik):
    """Validate and write an Ik to `path` atomically (temporary file in the same folder, then os.replace).

    Datasets are chunked along frames (256 frames) and gzip-compressed (level 4); zero-size datasets are
    stored contiguous and uncompressed.
    """
    path = Path(path)
    validate_ik(ik, source=str(path))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as f:
            f.attrs["kind"] = KIND
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["fps"] = float(ik.fps)
            f.attrs["kinematic_binding"] = ik.kinematic_binding
            for name in _NAME_ATTRS:
                f.attrs[name] = list(getattr(ik, name))
            for name, data in _arrays(ik).items():
                if data.size == 0:
                    f.create_dataset(name, data=data)
                else:
                    chunks = (min(CHUNK_FRAMES, data.shape[0]),) + data.shape[1:]
                    f.create_dataset(name, data=data, chunks=chunks, compression="gzip", compression_opts=GZIP_LEVEL)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _attr_string(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def read_ik(path):
    """Read and validate an ik.h5 file; returns an Ik. Raises ValueError naming the file and dataset."""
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
        names = {name: [_attr_string(v) for v in np.atleast_1d(f.attrs[name])] for name in _NAME_ATTRS}
        fps = f.attrs["fps"]
        fps = float(fps) if isinstance(fps, (float, np.floating)) else fps
        binding = _attr_string(f.attrs["kinematic_binding"])
        missing = [name for name in DATASETS if name not in f]
        if missing:
            _fail(source, missing[0], "missing dataset")
        extra = sorted(set(f.keys()) - set(DATASETS))
        if extra:
            _fail(source, extra[0], "unknown dataset")
        arrays = {name: f[name][()] for name in DATASETS}
    ik = Ik(kinematic_binding=binding, fps=fps, **names, **arrays)
    validate_ik(ik, source)
    return ik


# ---- the OpenSim motion file ----------------------------------------------------------------------

def write_ik_mot(path, times, coordinate_names, coordinate_kinds, coordinates, name="ik"):
    """Write coordinates as OpenSim's .mot, in the layout of its IK tool (session 9a): rotational coordinates in
    degrees, translations in metres, coupled coordinates in radians; header inDegrees=yes; tab-separated, LF.

    path             : the file to write (written through a temporary file, then os.replace)
    times            : float (T,), seconds, one per row (frame / fps)
    coordinate_names : C names, the columns after time
    coordinate_kinds : C strings, "rotation", "translation" or "coupled"
    coordinates      : float (T, C), radians, metres, or as the model defines a coupled coordinate
    name             : the first header line
    """
    path = Path(path)
    times = np.asarray(times, dtype=np.float64)
    values = np.array(coordinates, dtype=np.float64)                         # (T, C), a copy
    if values.shape != (len(times), len(coordinate_names)) or len(coordinate_kinds) != len(coordinate_names):
        raise ValueError(f"write_ik_mot: {path}: {len(times)} times, {len(coordinate_names)} names and "
                         f"{len(coordinate_kinds)} kinds do not fit coordinates of shape {values.shape}")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(times)):
        raise ValueError(f"write_ik_mot: {path}: times and coordinates must be finite")
    rotation = np.array([kind == "rotation" for kind in coordinate_kinds], dtype=bool)
    values[:, rotation] = np.degrees(values[:, rotation])
    lines = [name, "version=1", f"nRows={len(times)}", f"nColumns={len(coordinate_names) + 1}", "inDegrees=yes",
             "endheader", "time\t" + "\t".join(coordinate_names)]
    for t, row in zip(times, values):
        lines.append(f"{t:.8f}\t" + "\t".join(f"{v:.10f}" for v in row))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        Path(tmp_name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def read_ik_mot(path):
    """Read a .mot or .sto file: (times float64 (T,), column names after time, values float64 (T, C) as written)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    try:
        end = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
    except StopIteration:
        raise ValueError(f"{path}: <header>: no endheader line") from None
    header = lines[end + 1].split("\t")
    rows = [[float(v) for v in line.split("\t")] for line in lines[end + 2:] if line.strip()]
    data = np.array(rows, dtype=np.float64).reshape(len(rows), len(header))
    return data[:, 0], header[1:], data[:, 1:]
