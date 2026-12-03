"""Stage S4: person detection and 2D pose, every camera, every frame -> pose2d.h5 + records/s4.json.

Replicates Go2Kin v1: YOLOX-x HumanArt detector and RTMPose-x HALPE_26 run through
plain rtmlib 0.0.16 (the models of rtmlib's BodyWithFeet "performance" mode). Go2Kin
owns the frame loop instead of rtmlib's PoseTracker, and nothing is filtered,
reordered or silently dropped: every box the detector returns gets a pose, in the
detector's order. Between detection frames, boxes are rebuilt from the previous
frame's keypoints exactly as PoseTracker's no-tracking branch does.

Entry point: run_s4(videos, output_dir, config, device="cuda", workers=None, video_hashes=None).
"""

import importlib.metadata
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import av
import numpy as np

import go2kin_core
from go2kin_core.formats._json import CAMERA_ID_PATTERN
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.model_facts import find_model_facts
from go2kin_core.formats.pose2d import SHA256_PATTERN, Pose2d, Pose2dCamera, write_pose2d
from go2kin_core.formats.run_record import RunRecord, write_run_record
from go2kin_core.formats.video import read_video_info
from go2kin_core.methods.boxes import box_from_keypoints
from go2kin_core.pipeline.fingerprint import fingerprint

STAGE = "S4"
SPEC_VERSION = "0.1"
OUTPUT_FILE = "pose2d.h5"
RECORD_FILE = "records/s4.json"

# --- Method parameters (config) and their defaults ------------------------------------------
# Frames; detector run on every frame, so no box is propagated: session 2 spec and pose2d format page.
DEFAULT_DETECTION_INTERVAL = 1
# The detector and pose model v1 ran: rtmlib 0.0.16 tools/solution/body_with_feet.py:57 and :60.
DEFAULT_DETECTOR_MODEL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                          "yolox_x_8xb8-300e_humanart-a39d44ed.zip")
DEFAULT_POSE_MODEL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                      "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip")
PARAMETER_DEFAULTS = {
    "detection_interval": DEFAULT_DETECTION_INTERVAL,
    "detector_model": DEFAULT_DETECTOR_MODEL,
    "pose_model": DEFAULT_POSE_MODEL,
}

# --- Fixed values -------------------------------------------------------------------------
# Unitless; propagated box = keypoint box enlarged 1.25x about its centre:
# rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); inherited, unchecked.
BOX_EXPANSION = 1.25
FIXED = {
    "box_expansion": {
        "value": BOX_EXPANSION,
        "source": "rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); inherited, unchecked",
    },
}

# Libraries whose version can change the result: in the fingerprint. Everything else in
# `software` (Python, NumPy, h5py, go2kin_core) is recorded only.
FINGERPRINT_LIBRARIES = ("rtmlib", "onnxruntime", "opencv", "av")


# ---------------------------------------------------------------------------------------------
# The frame loop
# ---------------------------------------------------------------------------------------------

@dataclass
class FramePoses:
    """Detections of one frame, as the models returned them.

    boxes       : float (n, 4), boxes the pose model ran on, x1, y1, x2, y2, pixels
    bbox_source : 1 = boxes from the detector, 0 = propagated from the previous frame
    keypoints   : float (n, K, 2), pixels, raw (low-score keypoints keep rtmlib's invented location)
    scores      : float (n, K), pose model confidences
    """

    boxes: np.ndarray
    bbox_source: int
    keypoints: np.ndarray
    scores: np.ndarray


def estimate_poses(frames, detector, pose_model, detection_interval, box_expansion):
    """Detection and 2D pose for every frame of one video (ours; reproduces rtmlib 0.0.16
    PoseTracker's no-tracking branch, tools/solution/pose_tracker.py:223-258, without its
    detector-exception swallowing).

    frames             : iterable of uint8 (H, W, 3) BGR images, in frame order
    detector           : callable frame -> float (n, 4) boxes x1, y1, x2, y2 (pixels); n may be 0
    pose_model         : callable (frame, boxes) -> keypoints float (n, K, 2) pixels, scores float (n, K)
    detection_interval : int >= 1; the detector runs on frames 0, N, 2N, ...
    box_expansion      : float, enlargement of propagated boxes about their centre
    returns            : list of FramePoses, one per frame

    Frame i: on a detection frame the detector gives the boxes (bbox_source 1); otherwise
    each box is box_from_keypoints of the previous frame's raw keypoints (bbox_source 0).
    With no box, the pose model is not called (rtmlib's RTMPose would then run on the
    whole image). Slots keep the detector's order, then the previous frame's order.
    """
    if isinstance(detection_interval, bool) or not isinstance(detection_interval, int) or detection_interval < 1:
        raise ValueError(f"detection_interval must be an integer >= 1, got {detection_interval!r}")
    results = []
    previous_keypoints = np.zeros((0, 0, 2))
    for i, frame in enumerate(frames):
        if i % detection_interval == 0:
            boxes = detector(frame)                   # passed on unchanged, as rtmlib does
            bbox_source = 1
        elif len(previous_keypoints) > 0:
            boxes = box_from_keypoints(previous_keypoints, box_expansion)
            bbox_source = 0
        else:
            boxes = np.zeros((0, 4))
            bbox_source = 0

        if len(boxes) == 0:
            keypoints, scores = np.zeros((0, 0, 2)), np.zeros((0, 0))
        else:
            keypoints, scores = pose_model(frame, boxes)
            keypoints, scores = np.asarray(keypoints), np.asarray(scores)
            if keypoints.shape[0] != len(boxes) or scores.shape[0] != len(boxes):
                raise ValueError(f"frame {i}: the pose model returned {keypoints.shape[0]} poses "
                                 f"for {len(boxes)} boxes")
        results.append(FramePoses(boxes=np.asarray(boxes).reshape(len(boxes), 4), bbox_source=bbox_source,
                                  keypoints=keypoints, scores=scores))
        previous_keypoints = keypoints                # raw, as rtmlib propagates them
    return results


def pad_detections(frames, n_keypoints):
    """Padded arrays of the pose2d.h5 layout from per-frame results (ours).

    frames      : list of FramePoses, one per frame (F frames)
    n_keypoints : int, K
    returns     : dict with n_detections int32 (F,), keypoints float32 (F, D, K, 2) raw,
                  keypoint_scores float32 (F, D, K), bboxes float32 (F, D, 4),
                  bbox_scores float32 (F, D) all NaN (rtmlib does not return detector scores),
                  bbox_source int8 (F, D); empty slots NaN / -1. D = max detections per frame.
    """
    F = len(frames)
    n = np.array([len(fr.boxes) for fr in frames], dtype=np.int32)
    D = int(n.max()) if F else 0
    out = {
        "n_detections": n,
        "keypoints": np.full((F, D, n_keypoints, 2), np.nan, dtype=np.float32),
        "keypoint_scores": np.full((F, D, n_keypoints), np.nan, dtype=np.float32),
        "bboxes": np.full((F, D, 4), np.nan, dtype=np.float32),
        "bbox_scores": np.full((F, D), np.nan, dtype=np.float32),
        "bbox_source": np.full((F, D), -1, dtype=np.int8),
    }
    for f, fr in enumerate(frames):
        m = n[f]
        if m == 0:
            continue
        if fr.keypoints.shape[1:] != (n_keypoints, 2):
            raise ValueError(f"frame {f}: keypoints have shape {fr.keypoints.shape}, expected (n, {n_keypoints}, 2)")
        out["keypoints"][f, :m] = fr.keypoints
        out["keypoint_scores"][f, :m] = fr.scores
        out["bboxes"][f, :m] = fr.boxes
        out["bbox_source"][f, :m] = fr.bbox_source
    return out


def mask_low_score_keypoints(keypoints, scores):
    """Keypoints with a score <= 0 get NaN coordinates; scores are kept (pose2d format, Rules).

    rtmlib 0.0.16 sets such keypoints to location -1 before rescaling to image pixels
    (tools/pose_estimation/post_processings.py:137), which yields an invented point near
    the top-left of the box.

    keypoints : float (..., K, 2), pixels
    scores    : float (..., K)
    returns   : copy of keypoints, same dtype, NaN where scores <= 0
    """
    masked = np.array(keypoints, copy=True)
    masked[np.asarray(scores) <= 0] = np.nan       # NaN scores (empty slots) compare False: untouched
    return masked


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------

def resolve_model(url, role):
    """Model file and facts for a model URL: rtmlib's download_checkpoint (cache or download),
    SHA-256 of the file, and the packaged facts file with that hash (unknown hash -> ValueError).

    returns : (path, ModelFacts)
    """
    from rtmlib.tools.file import download_checkpoint

    path = Path(download_checkpoint(url)).resolve()
    facts = find_model_facts(sha256_file(path))
    if facts.role != role:
        raise ValueError(f"{path.name}: facts file says role {facts.role!r}, expected {role!r}")
    return path, facts


def check_session_shapes(session, facts):
    """Raise ValueError if the ONNX Runtime session's inputs or outputs differ from the facts file."""
    for what, ios, expected in (("inputs", session.get_inputs(), facts.inputs),
                                ("outputs", session.get_outputs(), facts.outputs)):
        got = [(io.name, list(io.shape)) for io in ios]
        want = [(e["name"], list(e["shape"])) for e in expected]
        if got != want:
            raise ValueError(f"{facts.file}: session {what} {got} differ from the facts file {want}")


def check_providers(session, device):
    """With device "cuda" (or "cuda:<id>"), raise RuntimeError unless CUDAExecutionProvider is active.

    No silent CPU fallback: ONNX Runtime falls back to the CPU when CUDA cannot be loaded.
    """
    providers = session.get_providers()
    if device.startswith("cuda") and "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"device {device!r} requested but the ONNX Runtime session runs on {providers}; "
                           "is onnxruntime-gpu installed with a working CUDA (README, GPU install)?")
    return providers


def build_model(path, facts, device):
    """rtmlib YOLOX or RTMPose on ONNX Runtime, built as rtmlib's BodyWithFeet builds them
    (tools/solution/body_with_feet.py:112-120), then checked against the facts file and device.

    returns : (model, providers); model is callable as in estimate_poses
    """
    from rtmlib import RTMPose, YOLOX

    width, height = facts.input_size
    if facts.role == "detector":
        # rtmlib's YOLOX reads model_input_size as (height, width) (yolox.py preprocess); 640 x 640 here.
        model = YOLOX(str(path), model_input_size=(height, width), backend="onnxruntime", device=device)
    else:
        model = RTMPose(str(path), model_input_size=(width, height), backend="onnxruntime", device=device)
    check_session_shapes(model.session, facts)
    providers = check_providers(model.session, device)
    return model, providers


def load_model(url, role, device):
    """resolve_model then build_model; returns (model, providers, facts)."""
    path, facts = resolve_model(url, role)
    model, providers = build_model(path, facts, device)
    return model, providers, facts


# ---------------------------------------------------------------------------------------------
# One camera (runs in a worker process)
# ---------------------------------------------------------------------------------------------

def read_frames(path):
    """Decode a video with PyAV (threaded), yielding uint8 (H, W, 3) BGR frames in order."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            yield frame.to_ndarray(format="bgr24")


def _process_camera(video, detection_interval, models, n_keypoints, device, build):
    """Worker: build both models, run estimate_poses on one video, return its padded arrays.

    models : {"detector": (path, facts), "pose": (path, facts)}
    build  : build_model, or a fake in tests (must be importable in a spawned process)
    """
    info = read_video_info(video)
    detector, detector_providers = build(*models["detector"], device)
    pose_model, pose_providers = build(*models["pose"], device)
    start = time.perf_counter()
    frames = estimate_poses(read_frames(video), detector, pose_model, detection_interval, BOX_EXPANSION)
    elapsed = time.perf_counter() - start
    return {
        "arrays": pad_detections(frames, n_keypoints),
        "image_size": (info["width"], info["height"]),
        "fps": info["fps"],
        "elapsed_s": elapsed,
        "providers": {"detector": list(detector_providers), "pose": list(pose_providers)},
    }


# ---------------------------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------------------------

def _now():
    return datetime.now().astimezone()


def s4_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user"."""
    config = {} if config is None else dict(config)
    unknown = sorted(set(config) - set(PARAMETER_DEFAULTS))
    if unknown:
        raise ValueError(f"S4 config: unknown keys {unknown} (allowed: {sorted(PARAMETER_DEFAULTS)})")
    parameters = {name: {"value": config.get(name, default), "source": "user" if name in config else "default"}
                  for name, default in PARAMETER_DEFAULTS.items()}
    interval = parameters["detection_interval"]["value"]
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise ValueError(f"S4 config: detection_interval must be an integer >= 1, got {interval!r}")
    for name in ("detector_model", "pose_model"):
        if not isinstance(parameters[name]["value"], str) or not parameters[name]["value"]:
            raise ValueError(f"S4 config: {name} must be a non-empty string (model URL)")
    return parameters


def _distribution_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _command_output(args):
    """stdout of a command, stripped, or None if it cannot run or fails."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _git_state():
    """(commit, dirty) of the git checkout go2kin_core runs from; (None, None) if not a checkout."""
    folder = str(Path(go2kin_core.__file__).resolve().parent)
    commit = _command_output(["git", "-C", folder, "rev-parse", "HEAD"])
    if not commit:
        return None, None
    status = _command_output(["git", "-C", folder, "status", "--porcelain", "--untracked-files=no"])
    return commit, None if status is None else bool(status)


def gpu_info(device):
    """(name, driver version) of the GPU a "cuda" / "cuda:<id>" device runs on, from nvidia-smi;
    (None, None) on CPU or if nvidia-smi is not available."""
    if not device.startswith("cuda"):
        return None, None
    index = int(device.split(":")[1]) if ":" in device else 0
    out = _command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    lines = out.splitlines() if out else []
    if index >= len(lines):
        return None, None
    name, _, driver = lines[index].partition(",")
    return name.strip(), driver.strip()


def software_versions():
    """Versions for the run record's `software` block; FINGERPRINT_LIBRARIES entries are plain strings."""
    import cv2
    import h5py
    import onnxruntime

    commit, dirty = _git_state()
    return {
        "go2kin_core": go2kin_core.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "av": av.__version__,
        "rtmlib": _distribution_version("rtmlib"),
        "onnxruntime": onnxruntime.__version__,
        "opencv": cv2.__version__,
        # Which packages provide the onnxruntime and cv2 modules (both pairs share one folder).
        "onnxruntime_distributions": {name: _distribution_version(name) for name in ("onnxruntime", "onnxruntime-gpu")
                                      if _distribution_version(name) is not None},
        "opencv_distributions": {name: _distribution_version(name) for name in
                                 ("opencv-python", "opencv-contrib-python")},
    }


def s4_fingerprint(video_hashes, parameters, model_hashes, software):
    """Fingerprint of an S4 run: parameter values (not their source) and FINGERPRINT_LIBRARIES only."""
    return fingerprint(
        input_hashes=dict(video_hashes),
        parameters={name: p["value"] for name, p in parameters.items()},
        spec_version=SPEC_VERSION,
        model_hashes=dict(model_hashes),
        library_versions={name: software[name] for name in FINGERPRINT_LIBRARIES},
    )


def camera_qa(arrays, elapsed_s):
    """Quality figures of one camera, from its padded arrays (keypoints raw, before masking)."""
    n = arrays["n_detections"]
    F, D = arrays["bbox_source"].shape
    filled = np.arange(D)[None, :] < n[:, None]                        # (F, D)
    scores = arrays["keypoint_scores"][filled]                         # (detections, K)
    return {
        "frames": int(F),
        "frames_with_detection": int(np.count_nonzero(n)),
        "max_detections": int(D),
        "propagated_boxes": int(np.count_nonzero(arrays["bbox_source"] == 0)),
        "keypoints_nan_low_score": int(np.count_nonzero(scores <= 0)),
        "mean_keypoint_score": float(scores.mean()) if scores.size else None,
        "throughput_fps": float(F / elapsed_s) if elapsed_s > 0 else None,
    }


def _check_videos(videos, video_hashes):
    if not videos:
        raise ValueError("S4: no videos")
    paths = {}
    for cam_id, path in videos.items():
        if not isinstance(cam_id, str) or not CAMERA_ID_PATTERN.match(cam_id):
            raise ValueError(f"S4: camera ID {cam_id!r} does not match ^cam\\d{{2}}$")
        path = Path(path)
        if not path.is_absolute():
            raise ValueError(f"S4: {cam_id}: video path must be absolute, got {path}")
        if not path.is_file():
            raise ValueError(f"S4: {cam_id}: video {path} not found")
        paths[cam_id] = path
    if video_hashes is not None:
        if set(video_hashes) != set(videos):
            raise ValueError(f"S4: video_hashes has cameras {sorted(video_hashes)}, videos has {sorted(videos)}")
        for cam_id, value in video_hashes.items():
            if not isinstance(value, str) or not SHA256_PATTERN.match(value):
                raise ValueError(f"S4: video_hashes[{cam_id!r}] is not 64 lower-case hexadecimal characters")
    return paths


def run_s4(videos, output_dir, config, device="cuda", workers=None, video_hashes=None):
    """Run stage S4: detection and 2D pose on every frame of every camera.

    videos       : dict camera ID -> absolute path of the video
    output_dir   : folder that does not exist or is empty; S4 writes pose2d.h5 and records/s4.json there
    config       : dict with any of detection_interval (default 1), detector_model, pose_model
                   (model URLs, default the models v1 ran); None = all defaults
    device       : "cuda" (default; raises if CUDA is not active) or "cpu"; recorded, not fingerprinted
    workers      : number of worker processes, one camera each at a time; default one per video
    video_hashes : optional dict camera ID -> SHA-256 of each video, to skip rehashing
    returns      : the RunRecord written. If any camera fails: a "failed" record is written,
                   no pose2d.h5, and the error is raised.
    """
    return _run_s4(videos, output_dir, config, device, workers, video_hashes,
                   resolve=resolve_model, build=build_model)


def _run_s4(videos, output_dir, config, device, workers, video_hashes, resolve, build):
    """run_s4 with the model resolver and builder as arguments (tests pass fakes)."""
    started = _now()
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        raise ValueError(f"S4: output_dir must be absolute, got {output_dir}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"S4: output_dir {output_dir} exists and is not an empty folder")
    parameters = s4_parameters(config)
    paths = _check_videos(videos, video_hashes)
    if workers is None:
        workers = len(paths)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"S4: workers must be an integer >= 1, got {workers!r}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "records").mkdir()

    run_id = started.strftime("%Y-%m-%dT%H-%M-%S")
    software = software_versions()
    warnings, qa, models_record, outputs = [], {}, {}, {}
    fingerprint_value = None
    gpu, driver = gpu_info(device)
    execution = {"device": device, "gpu": gpu, "driver": driver, "workers": workers, "start_method": "spawn",
                 "providers": {}}
    hashes = {}
    try:
        hashes = dict(video_hashes) if video_hashes is not None else {c: sha256_file(p) for c, p in paths.items()}
        models = {"detector": resolve(parameters["detector_model"]["value"], "detector"),
                  "pose": resolve(parameters["pose_model"]["value"], "pose")}
        models_record = {role: {"facts_file": facts.facts_file, **facts.data} for role, (_, facts) in models.items()}
        pose_facts = models["pose"][1]
        keypoint_names = list(pose_facts.data["keypoint_names"]["value"])
        fingerprint_value = s4_fingerprint(hashes, parameters,
                                           {role: facts.sha256 for role, (_, facts) in models.items()}, software)

        results, errors = {}, {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            futures = {cam_id: pool.submit(_process_camera, path, parameters["detection_interval"]["value"],
                                           models, len(keypoint_names), device, build)
                       for cam_id, path in paths.items()}
            for cam_id, future in futures.items():
                try:
                    results[cam_id] = future.result()
                except Exception as exc:  # recorded per camera; the stage fails below
                    errors[cam_id] = exc
        for cam_id, exc in errors.items():
            warnings.append(f"{cam_id}: {type(exc).__name__}: {exc}")
        if errors:
            first = next(iter(errors.values()))
            raise RuntimeError(f"S4 failed for {sorted(errors)}: " + "; ".join(warnings)) from first

        cameras = {}
        for cam_id, result in results.items():
            arrays = result["arrays"]
            qa[cam_id] = camera_qa(arrays, result["elapsed_s"])
            execution["providers"][cam_id] = result["providers"]
            arrays["keypoints"] = mask_low_score_keypoints(arrays["keypoints"], arrays["keypoint_scores"])
            cameras[cam_id] = Pose2dCamera(image_size=result["image_size"], fps=result["fps"],
                                           video_sha256=hashes[cam_id], video_file=paths[cam_id].name, **arrays)
        pose2d = Pose2d(keypoint_set=pose_facts.data["keypoint_set"], keypoint_names=keypoint_names,
                        cameras=cameras)
        write_pose2d(output_dir / OUTPUT_FILE, pose2d)
        outputs = {"pose2d": {"file": OUTPUT_FILE, "sha256": sha256_file(output_dir / OUTPUT_FILE)}}
        status = "completed"
    except BaseException as exc:
        if not warnings:
            warnings.append(f"{type(exc).__name__}: {exc}")
        record = _record(run_id, "failed", started, paths, hashes, outputs, parameters, models_record, software,
                         execution, fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
        raise
    record = _record(run_id, status, started, paths, hashes, outputs, parameters, models_record, software,
                     execution, fingerprint_value, warnings, qa)
    write_run_record(output_dir / RECORD_FILE, record)
    return record


def _record(run_id, status, started, paths, hashes, outputs, parameters, models, software, execution,
            fingerprint_value, warnings, qa):
    finished = _now()
    return RunRecord(
        stage=STAGE,
        spec_version=SPEC_VERSION,
        run_id=run_id,
        status=status,
        started_at=started.isoformat(timespec="seconds"),
        finished_at=finished.isoformat(timespec="seconds"),
        duration_s=(finished - started).total_seconds(),
        inputs={"videos": {cam_id: {"file": paths[cam_id].name, "sha256": hashes[cam_id]}
                           for cam_id in paths if cam_id in hashes}},
        outputs=outputs,
        parameters=parameters,
        fingerprint=fingerprint_value,
        fixed=FIXED,
        models=models,
        software=software,
        execution=execution,
        warnings=warnings,
        qa=qa,
    )
