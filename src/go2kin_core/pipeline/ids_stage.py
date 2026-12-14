"""The ids stage: which detections are the same person, across cameras and frames -> ids.h5 + records/ids.json.

Reads pose2d.h5 and records/pose2d.json of the run folder, and the run's frozen calibration.json
and sync.json. In order: duplicates are set aside (per camera and frame); detections are
associated into persons (per common frame); persons are tracked over the frames; short tracks
are removed and the rest ordered by frames seen. Methods: methods/ids_methods.py. Format:
docs/formats/ids.md.

The association keypoints are a fact of the pose model: the model's SHA-256 is read from
records/pose2d.json and its packaged facts file is found by that hash (find_model_facts).

Fingerprint (ids_fingerprint): SHA-256 of pose2d.h5, of the calibration and of the sync;
parameter values; fixed values (FIXED[STAGE], the association keypoints and the three
undistortion constants of methods/camera.py, values only); SPEC_VERSION; no model hashes (the
pose model is covered by the hash of pose2d.h5); FINGERPRINT_LIBRARIES versions.
ids_run_fingerprint gives it without running the stage.

Entry point: ids_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None,
calibration=None, sync=None).

Parameters (defaults) and fixed values: DEFAULTS[STAGE] and FIXED[STAGE], in
pipeline/method_parameters.py.
"""

import math
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import go2kin_core
from go2kin_core.formats.calibration import read_calibration, rotation_matrix
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ids_formats import Ids, write_ids
from go2kin_core.formats.model_facts import find_model_facts
from go2kin_core.formats.pose2d_formats import read_pose2d
from go2kin_core.formats.run_record import RunRecord, read_run_record, write_run_record
from go2kin_core.formats.sync import read_sync
from go2kin_core.methods import camera
from go2kin_core.methods.camera import focal_length, normalised_projection_matrix, undistort_points
from go2kin_core.methods.ids_methods import (
    associate_frame,
    duplicate_distances,
    mark_duplicates,
    order_tracks,
    person_joints,
    remove_short_tracks,
    track_persons,
    track_statistics,
)
from go2kin_core.methods.time import offsets_in_frames
from go2kin_core.pipeline import pose2d_stage
from go2kin_core.pipeline.fingerprint import fingerprint
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.run_environment import git_state, now

STAGE = "ids"
SPEC_VERSION = "0.4"     # 0.4: the pair cost is the exact angle, not the normalised reprojection error (session 4k)
                         # 0.3: a joint behind a camera is left out of the pair cost (session 4i)
                         # 0.2: an unpaired detection costs the limit in the assignment (session 4g)
OUTPUT_FILE = "ids.h5"
RECORD_FILE = "records/ids.json"

# Libraries whose version can change the result: in the fingerprint. SciPy decides the
# assignments (linear_sum_assignment) and the groups; OpenCV undistorts the points. Everything
# else in `software` (Python, NumPy, h5py, go2kin_core) is recorded only.
FINGERPRINT_LIBRARIES = ("scipy", "opencv")

# The constants of methods/camera.py that the stage depends on, recorded under `fixed` and in the
# fingerprint: record name -> (constant name in methods/camera.py). Reasons: docs/parameters.md.
UNDISTORTION_CONSTANTS = {
    "undistort_max_iterations": "UNDISTORT_MAX_ITERATIONS",
    "undistort_tolerance_px": "UNDISTORT_TOLERANCE_PX",
    "round_trip_tolerance_px": "ROUND_TRIP_TOLERANCE_PX",
}


# ---------------------------------------------------------------------------------------------
# Parameters, inputs, fingerprint
# ---------------------------------------------------------------------------------------------

def ids_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user".

    Every parameter is a finite number above 0 (not a boolean); unknown keys are refused.
    """
    config = {} if config is None else dict(config)
    defaults = DEFAULTS[STAGE]
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError(f"ids config: unknown keys {unknown} (allowed: {sorted(defaults)})")
    parameters = {name: {"value": config.get(name, default), "source": "user" if name in config else "default"}
                  for name, default in defaults.items()}
    for name, p in parameters.items():
        value = p["value"]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"ids config: {name} must be a finite number above 0, got {value!r}")
    return parameters


@dataclass(eq=False)
class IdsInputs:
    """What the stage reads, checked (_read_inputs).

    files  : input name ("pose2d", "calibration", "sync") -> {"file": name, "sha256": hex}
    pose2d, calibration, sync : the files' contents (Pose2d, Calibration, Sync)
    cameras : camera IDs, in the order of pose2d.h5
    fps     : float, the common frame rate (Hz)
    association_keypoints : list of keypoint names, from the pose model's facts
    facts_source : str, where the association keypoints come from (facts file and its source)
    """

    files: dict
    pose2d: object
    calibration: object
    sync: object
    cameras: list
    fps: float
    association_keypoints: list
    facts_source: str


def _read_inputs(output_dir, calibration, sync, find_facts, files):
    """Read and check the stage's inputs; fills `files` (name -> file entry) as each file is hashed.

    Raises ValueError naming the file and what it lacks.
    """
    for name, path in (("calibration", calibration), ("sync", sync)):
        if path is None:
            raise ValueError(f"ids: {name} is None; the ids stage reads {name}.json")
        if not Path(path).is_absolute():
            raise ValueError(f"ids: {name} path must be absolute, got {path}")
    calibration, sync = Path(calibration), Path(sync)
    pose2d_path = output_dir / pose2d_stage.OUTPUT_FILE
    record_path = output_dir / pose2d_stage.RECORD_FILE
    for path in (pose2d_path, record_path, calibration, sync):
        if not path.is_file():
            raise ValueError(f"ids: {path} not found")
    for name, path in (("pose2d", pose2d_path), ("calibration", calibration), ("sync", sync)):
        files[name] = {"file": path.name, "sha256": sha256_file(path)}

    pose2d = read_pose2d(pose2d_path)
    cal = read_calibration(calibration)
    syn = read_sync(sync)
    cameras = list(pose2d.cameras)
    if len(cameras) < 2:
        raise ValueError(f"ids: {pose2d_path} has {len(cameras)} camera(s); association needs at least 2")
    missing = [c for c in cameras if c not in cal.cameras]
    if missing:
        raise ValueError(f"ids: cameras {missing} of {pose2d_path} are not in {calibration}")
    if syn.status != "synced":
        raise ValueError(f"ids: {sync} has status {syn.status!r} and holds no offsets; the ids stage needs them")
    missing = [c for c in cameras if c not in syn.offsets_s]
    if missing:
        raise ValueError(f"ids: cameras {missing} of {pose2d_path} are not in {sync}")
    rates = {c: pose2d.cameras[c].fps for c in cameras}
    if len(set(rates.values())) != 1:
        raise ValueError(f"ids: the cameras of {pose2d_path} have different frame rates {rates} (Hz); "
                         "the common timeline needs one frame rate")

    # The pose model's identity: its SHA-256, from the pose2d record of this pose2d.h5.
    record = read_run_record(record_path)
    if record.outputs.get("pose2d", {}).get("sha256") != files["pose2d"]["sha256"]:
        raise ValueError(f"ids: {record_path} does not describe {pose2d_path} (its SHA-256 differs), so the "
                         "pose model that made the file is not known")
    sha256 = record.models.get("pose", {}).get("sha256")
    if not isinstance(sha256, str):
        raise ValueError(f"ids: {record_path} has no models.pose.sha256 (the pose model's SHA-256)")
    facts = find_facts(sha256)
    entry = facts.data.get("association_keypoints")
    if not isinstance(entry, dict) or not isinstance(entry.get("value"), list):
        raise ValueError(f"ids: the facts of the pose model {sha256} ({facts.facts_file}) have no "
                         "association_keypoints")
    names = list(entry["value"])
    missing = [n for n in names if n not in pose2d.keypoint_names]
    if missing:
        raise ValueError(f"ids: association keypoints {missing} of {facts.facts_file} are not in the "
                         f"keypoint_names of {pose2d_path}")
    return IdsInputs(files=files, pose2d=pose2d, calibration=cal, sync=syn, cameras=cameras,
                     fps=float(rates[cameras[0]]), association_keypoints=names,
                     facts_source=f"model facts {facts.facts_file}: {entry.get('source')}")


def fixed_values(association_keypoints, facts_source):
    """The record's `fixed` block: FIXED[STAGE], the association keypoints and the undistortion constants.

    returns : name -> {"value", "source"}
    """
    fixed = {name: dict(entry) for name, entry in FIXED[STAGE].items()}
    fixed["association_keypoints"] = {"value": list(association_keypoints), "source": facts_source}
    fixed.update(undistortion_fixed_values())
    return fixed


def undistortion_fixed_values():
    """The record's `fixed` entries of the undistortion constants of methods/camera.py (UNDISTORTION_CONSTANTS).

    Shared by the stages that undistort keypoints (ids, pose3d).
    returns : record name -> {"value", "source"}, in the order of UNDISTORTION_CONSTANTS
    """
    return {name: {"value": getattr(camera, constant),
                   "source": f"methods/camera.py {constant} (session 4a; docs/parameters.md)"}
            for name, constant in UNDISTORTION_CONSTANTS.items()}


def library_versions():
    """Versions of FINGERPRINT_LIBRARIES (module versions)."""
    import cv2
    import scipy

    return {"scipy": scipy.__version__, "opencv": cv2.__version__}


def software_versions():
    """Versions for the run record's `software` block; FINGERPRINT_LIBRARIES entries are plain strings."""
    import h5py

    commit, dirty = git_state()
    return {
        "go2kin_core": go2kin_core.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        **library_versions(),
    }


def ids_fingerprint(input_hashes, parameters, fixed, libraries):
    """Fingerprint of an ids run: input hashes, parameter and fixed values (not their source),
    SPEC_VERSION and FINGERPRINT_LIBRARIES versions; no model hashes.

    input_hashes : {"pose2d", "calibration", "sync"} -> SHA-256
    parameters   : name -> {"value", "source"} (ids_parameters)
    fixed        : name -> {"value", "source"} (fixed_values)
    libraries    : dict holding at least FINGERPRINT_LIBRARIES -> version
    """
    return fingerprint(
        input_hashes=dict(input_hashes),
        parameters={name: p["value"] for name, p in parameters.items()},
        fixed={name: f["value"] for name, f in fixed.items()},
        spec_version=SPEC_VERSION,
        model_hashes={},
        library_versions={name: libraries[name] for name in FINGERPRINT_LIBRARIES},
    )


def _fingerprint_and_inputs(output_dir, parameters, calibration, sync, find_facts, files):
    """Read the inputs and compute the fingerprint; used by the run and by ids_run_fingerprint alike.

    returns : (fingerprint, IdsInputs, fixed)
    """
    inputs = _read_inputs(output_dir, calibration, sync, find_facts, files)
    fixed = fixed_values(inputs.association_keypoints, inputs.facts_source)
    hashes = {name: entry["sha256"] for name, entry in inputs.files.items()}
    return ids_fingerprint(hashes, parameters, fixed, library_versions()), inputs, fixed


def ids_run_fingerprint(videos, output_dir, config, video_hashes=None, calibration=None, sync=None):
    """The fingerprint ids_run would record for these arguments, without running the stage.

    Arguments as in ids_run (videos and video_hashes are not used).
    returns : str, "sha256:" + 64 hex characters
    """
    return _ids_run_fingerprint(videos, output_dir, config, video_hashes, calibration, sync,
                                find_facts=find_model_facts)


def _ids_run_fingerprint(videos, output_dir, config, video_hashes, calibration, sync, find_facts):
    """ids_run_fingerprint with the facts finder as an argument (tests pass a fake)."""
    # videos and video_hashes are not used: the ids stage reads pose2d.h5, not the videos
    parameters = ids_parameters(config)
    output_dir = _check_output_dir(output_dir)
    return _fingerprint_and_inputs(output_dir, parameters, calibration, sync, find_facts, {})[0]


# ---------------------------------------------------------------------------------------------
# The common timeline and the per-frame arrays
# ---------------------------------------------------------------------------------------------

def common_timeline(n_frames, shifts):
    """Frame of each camera at each common frame (ids format, Conventions).

    n_frames : list of C ints, frames in each camera's video
    shifts   : list of C ints, camera c's frame at common frame f is f + shifts[c]
    returns  : int32 (F, C), -1 where f + shifts[c] is outside camera c's video;
               F = max(0, max_c(n_frames[c] - shifts[c])), the last common frame at which any camera has a frame
    """
    n_frames, shifts = np.asarray(n_frames, dtype=np.int64), np.asarray(shifts, dtype=np.int64)
    F = max(0, int((n_frames - shifts).max(initial=0)))
    frame = np.arange(F)[:, None] + shifts[None, :]                                # (F, C)
    inside = (frame >= 0) & (frame < n_frames[None, :])
    return np.where(inside, frame, -1).astype(np.int32)


def timeline_arrays(pose2d, cameras, camera_frame):
    """pose2d arrays of every camera on the common timeline, padded to one detection axis.

    returns dict: keypoints float64 (F, C, D, K, 2) raw pixels, keypoint_scores float64 (F, C, D, K),
                  bboxes float64 (F, C, D, 4), n_detections int (F, C) (0 where the camera has no
                  frame); NaN in empty slots. D = the largest D over the cameras.
    """
    F, C = camera_frame.shape
    K = len(pose2d.keypoint_names)
    D = max(pose2d.cameras[c].max_detections for c in cameras)
    out = {"keypoints": np.full((F, C, D, K, 2), np.nan), "keypoint_scores": np.full((F, C, D, K), np.nan),
           "bboxes": np.full((F, C, D, 4), np.nan), "n_detections": np.zeros((F, C), dtype=np.int64)}
    for c, cam_id in enumerate(cameras):
        cam = pose2d.cameras[cam_id]
        has_frame = camera_frame[:, c] >= 0                                        # (F,)
        own = camera_frame[has_frame, c]                                           # (n,) the camera's own frames
        Dc = cam.max_detections
        out["keypoints"][has_frame, c, :Dc] = cam.keypoints[own]
        out["keypoint_scores"][has_frame, c, :Dc] = cam.keypoint_scores[own]
        out["bboxes"][has_frame, c, :Dc] = cam.bboxes[own]
        out["n_detections"][has_frame, c] = cam.n_detections[own]
    return out


# ---------------------------------------------------------------------------------------------
# The method, on the stage's inputs
# ---------------------------------------------------------------------------------------------

def compute_ids(inputs, parameters, fixed):
    """The ids stage's method on checked inputs (steps 3 to 6 of the stage).

    inputs     : IdsInputs
    parameters : name -> {"value", "source"}; fixed : name -> {"value", "source"}
    returns    : (Ids, counts), counts holding the figures the qa block needs
    """
    p = {name: entry["value"] for name, entry in parameters.items()}
    x = {name: entry["value"] for name, entry in fixed.items()}
    cameras, fps = inputs.cameras, inputs.fps
    C = len(cameras)
    pose2d, cal = inputs.pose2d, inputs.calibration
    association_joints = np.array([pose2d.keypoint_names.index(n) for n in x["association_keypoints"]])

    # Step 3: the common timeline; projection matrices and normalised points per camera.
    shifts = offsets_in_frames({c: inputs.sync.offsets_s[c] for c in cameras}, {c: fps for c in cameras})
    camera_frame = common_timeline([pose2d.cameras[c].n_frames for c in cameras], [shifts[c] for c in cameras])
    F = camera_frame.shape[0]
    a = timeline_arrays(pose2d, cameras, camera_frame)
    D = a["keypoints"].shape[2]
    projections = np.stack([normalised_projection_matrix(rotation_matrix(cal.cameras[c]), cal.cameras[c].translation)
                            for c in cameras])                                       # (C, 3, 4)
    points = np.full_like(a["keypoints"], np.nan)                                   # (F, C, D, K, 2) normalised
    points_not_undistorted = 0
    for c, cam_id in enumerate(cameras):
        cam = cal.cameras[cam_id]
        points[:, c] = undistort_points(a["keypoints"][:, c], cam.matrix, cam.distortions, cam.model)
        given = np.all(np.isfinite(a["keypoints"][:, c]), axis=-1)                  # (F, D, K)
        points_not_undistorted += int(np.sum(given & ~np.all(np.isfinite(points[:, c]), axis=-1)))

    # Step 4: duplicates, per camera and frame (raw pixels and boxes).
    duplicate_of = np.full((F, C, D), -1, dtype=np.int32)
    for f in range(F):
        for c in range(C):
            n = a["n_detections"][f, c]
            if n == 0:
                continue
            distances = duplicate_distances(a["keypoints"][f, c, :n], a["keypoint_scores"][f, c, :n],
                                            a["bboxes"][f, c, :n], x["duplicate_keypoint_score"])
            duplicate_of[f, c, :n] = mark_duplicates(distances, a["keypoint_scores"][f, c, :n],
                                                     p["duplicate_threshold"])

    # Step 5: association, per common frame.
    filled = np.arange(D)[None, None, :] < a["n_detections"][:, :, None]             # (F, C, D)
    available = filled & (duplicate_of == -1)
    frames = []                       # per frame: (person_detections (P, C), n_pairs (P,), mean cost (P,), joints (P, J, 3))
    n_conflicts = n_joints_behind = 0
    for f in range(F):
        detections, person_n_pairs, person_mean_cost, conflicts, behind = associate_frame(
            points[f], a["keypoint_scores"][f], available[f], projections, association_joints,
            x["joint_score"], x["min_shared_joints"], p["pair_threshold_rad"], x["min_cameras"])
        person_3d = person_joints(points[f], a["keypoint_scores"][f], detections, projections,
                                  association_joints, x["joint_score"])            # (P, J, 3)
        frames.append((detections, person_n_pairs, person_mean_cost, person_3d))
        n_conflicts += conflicts
        n_joints_behind += behind

    # Step 6: tracking, short tracks, order.
    P_max = max((len(fr[0]) for fr in frames), default=0)
    J = len(association_joints)
    joints = np.full((F, P_max, J, 3), np.nan)
    present = np.zeros((F, P_max), dtype=bool)
    for f, fr in enumerate(frames):
        joints[f, :len(fr[0])] = fr[3]
        present[f, :len(fr[0])] = True
    track_of, match_distance = track_persons(joints, present, fps, p["track_memory_s"], p["track_distance_m"],
                                             x["min_shared_joints"])
    track_of, n_tracks_removed, n_frames_removed = remove_short_tracks(track_of, fps, p["min_time_seen_s"])
    track_of, _ = order_tracks(track_of)
    statistics = track_statistics(track_of, match_distance)

    T = int(track_of.max(initial=-1)) + 1
    ids = np.full((F, T, C), -1, dtype=np.int32)
    n_pairs = np.zeros((F, T), dtype=np.int32)
    pair_cost = np.full((F, T), np.nan, dtype=np.float32)
    for f, (detections, person_n_pairs, person_mean_cost, _) in enumerate(frames):
        for row in range(len(detections)):
            t = track_of[f, row]
            if t >= 0:
                ids[f, t] = detections[row]
                n_pairs[f, t] = person_n_pairs[row]
                pair_cost[f, t] = person_mean_cost[row]
    result = Ids(cameras=list(cameras), fps=fps, camera_frame=camera_frame, ids=ids, duplicate_of=duplicate_of,
                 n_pairs=n_pairs, pair_cost=pair_cost)
    counts = {"filled": filled, "statistics": statistics, "n_conflicts": n_conflicts,
              "n_joints_behind": n_joints_behind, "short_tracks_removed": (n_tracks_removed, n_frames_removed),
              "points_not_undistorted": points_not_undistorted}
    return result, counts


def ids_qa(result, counts, focal_lengths_px, pair_threshold_rad):
    """The record's qa block (docs/formats/run_record.md, section ids); JSON-ready, no NaN.

    result : Ids; counts : from compute_ids; focal_lengths_px : list of C focal lengths (px)
    """
    cameras, ids, duplicate_of = result.cameras, result.ids, result.duplicate_of
    seen = np.any(ids >= 0, axis=2)                                                # (F, P)
    persons_per_frame = seen.sum(axis=1)                                           # (F,)
    in_person = np.zeros(duplicate_of.shape, dtype=bool)                           # (F, C, D)
    f, p, c = np.nonzero(ids >= 0)
    in_person[f, c, ids[f, p, c]] = True
    unassigned = counts["filled"] & (duplicate_of == -1) & ~in_person
    costs = result.pair_cost[seen].astype(np.float64)
    focal = float(np.median(focal_lengths_px))
    first, last, frames_seen, longest_gap, largest_distance = counts["statistics"]

    def quantiles(values, scale=1.0):
        if values.size == 0:
            return {"median": None, "p95": None}
        return {"median": float(np.median(values)) * scale, "p95": float(np.percentile(values, 95)) * scale}

    return {
        "n_frames": int(result.n_frames),
        "fps": float(result.fps),
        "duplicates_marked": {cam: int(np.sum(duplicate_of[:, k] >= 0)) for k, cam in enumerate(cameras)},
        "frames_by_person_count": {"0": int(np.sum(persons_per_frame == 0)), "1": int(np.sum(persons_per_frame == 1)),
                                   "2": int(np.sum(persons_per_frame == 2)),
                                   "3_or_more": int(np.sum(persons_per_frame >= 3))},
        "tracks": [{"first_frame": int(first[t]), "last_frame": int(last[t]), "frames_seen": int(frames_seen[t])}
                   for t in range(len(first))],
        "mean_cameras_per_person": float((ids >= 0).sum(axis=2)[seen].mean()) if seen.any() else None,
        "unassigned_detections": {cam: int(unassigned[:, k].sum()) for k, cam in enumerate(cameras)},
        "pair_cost_rad": quantiles(costs),
        "pair_cost_px": {**quantiles(costs, focal), "focal_length_px": focal},
        "pair_threshold_px": float(pair_threshold_rad) * focal,
        "joints_behind_camera": int(counts["n_joints_behind"]),
        "same_camera_conflicts": int(counts["n_conflicts"]),
        "largest_matched_distance_m": (float(np.nanmax(largest_distance))
                                       if np.isfinite(largest_distance).any() else None),
        "longest_gap_bridged_frames": int(longest_gap.max(initial=0)),
        "short_tracks_removed": {"tracks": int(counts["short_tracks_removed"][0]),
                                 "frames": int(counts["short_tracks_removed"][1])},
        "points_not_undistorted": int(counts["points_not_undistorted"]),
    }


# ---------------------------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------------------------

def _check_output_dir(output_dir):
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        raise ValueError(f"ids: output_dir must be absolute, got {output_dir}")
    if not output_dir.is_dir():
        raise ValueError(f"ids: output_dir {output_dir} is not a folder (it must hold pose2d.h5)")
    return output_dir


def ids_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None, calibration=None, sync=None):
    """Run the ids stage: duplicates, association and tracking of the detections of pose2d.h5.

    videos       : not used (the stage reads pose2d.h5); kept so that every stage has the same arguments
    output_dir   : absolute path of the run folder holding pose2d.h5 and records/pose2d.json; its name is
                   the record's run_id. The stage writes ids.h5 and records/ids.json there, and refuses if
                   either already exists
    config       : dict with any of the DEFAULTS["ids"] parameters; None = all defaults
    device, workers, video_hashes : not used (the stage runs on the CPU, in this process); kept so that
                   every stage has the same arguments
    calibration  : absolute path of the run's frozen calibration.json
    sync         : absolute path of the run's frozen sync.json (status "synced")
    returns      : the RunRecord written. If the run fails after the folder checks: a "failed" record
                   is written, no ids.h5 is left, and the error is raised.
    """
    return _ids_run(videos, output_dir, config, device, workers, video_hashes, calibration, sync,
                    find_facts=find_model_facts)


def _ids_run(videos, output_dir, config, device, workers, video_hashes, calibration, sync, find_facts):
    """ids_run with the facts finder as an argument (tests pass a fake)."""
    # videos, device, workers and video_hashes are not used: see ids_run
    started = now()
    output_dir = _check_output_dir(output_dir)
    for name in (OUTPUT_FILE, RECORD_FILE):
        if (output_dir / name).exists():
            raise ValueError(f"ids: {output_dir / name} already exists; not overwriting")
    parameters = ids_parameters(config)
    (output_dir / "records").mkdir(exist_ok=True)

    run_id = output_dir.name                        # the run ID is the name of the run folder
    software = software_versions()
    files, fixed, qa, warnings, outputs = {}, {}, {}, [], {}
    fingerprint_value = None
    try:
        fingerprint_value, inputs, fixed = _fingerprint_and_inputs(output_dir, parameters, calibration, sync,
                                                                   find_facts, files)
        result, counts = compute_ids(inputs, parameters, fixed)
        focal_lengths = [focal_length(inputs.calibration.cameras[c].matrix) for c in inputs.cameras]
        qa = ids_qa(result, counts, focal_lengths, parameters["pair_threshold_rad"]["value"])
        if qa["same_camera_conflicts"] > 0:
            warnings.append(f"{qa['same_camera_conflicts']} same-camera conflict(s): a group held two detections "
                            "of one camera; the one with the lower mean pair cost was kept")
        if qa["points_not_undistorted"] > 0:
            warnings.append(f"{qa['points_not_undistorted']} keypoint(s) could not be undistorted (the round "
                            "trip failed) and were left out")
        write_ids(output_dir / OUTPUT_FILE, result)
        outputs = {"ids": {"file": OUTPUT_FILE, "sha256": sha256_file(output_dir / OUTPUT_FILE)}}
        record = _record(run_id, "completed", started, files, outputs, parameters, fixed, software,
                         fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
    except BaseException as exc:
        warnings.append(f"{type(exc).__name__}: {exc}")
        # A failed run leaves no output beside its record. ids.h5 did not exist on entry
        # (checked above, before the try), so this file can only be this run's.
        outputs = {}
        (output_dir / OUTPUT_FILE).unlink(missing_ok=True)
        record = _record(run_id, "failed", started, files, outputs, parameters, fixed, software,
                         fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
        raise
    return record


def _record(run_id, status, started, files, outputs, parameters, fixed, software, fingerprint_value, warnings, qa):
    finished = now()
    return RunRecord(
        stage=STAGE,
        spec_version=SPEC_VERSION,
        run_id=run_id,
        status=status,
        started_at=started.isoformat(timespec="seconds"),
        finished_at=finished.isoformat(timespec="seconds"),
        duration_s=(finished - started).total_seconds(),
        inputs=dict(files),
        outputs=outputs,
        parameters=parameters,
        fingerprint=fingerprint_value,
        fixed=fixed,
        models={},
        software=software,
        execution={},
        warnings=warnings,
        qa=qa,
    )
