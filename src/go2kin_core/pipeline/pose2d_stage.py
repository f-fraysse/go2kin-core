"""The pose2d stage: person detection (every detection_interval frames) and 2D pose (every frame), every camera
-> pose2d.h5 + records/pose2d.json.

Runs the models of Go2Kin v1: YOLOX-x HumanArt detector and RTMPose-x HALPE_26 through
plain rtmlib 0.0.16 (the models of rtmlib's BodyWithFeet "performance" mode). Go2Kin
owns the frame loop instead of rtmlib's PoseTracker, and nothing is filtered,
reordered or silently dropped: every box the detector returns gets a pose, in the
detector's order. Between detection frames, each box is rebuilt from the previous
frame's keypoints by our rule (methods/boxes.py, propagated_boxes; session 6b), not
PoseTracker's: a pose whose rebuilt box is empty gets no pose until the next detection
frame, and is counted in the record's qa (poses_without_box).

Fingerprint (pose2d_fingerprint): video hashes, parameter values except the model URLs
(FINGERPRINT_EXCLUDED_PARAMETERS), fixed values (FIXED[STAGE], values only), SPEC_VERSION,
model file hashes and FINGERPRINT_LIBRARIES versions. pose2d_run_fingerprint gives it without running the stage.

Entry point: pose2d_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None).
"""

import platform
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import av
import numpy as np

import go2kin_core
from go2kin_core.formats._json import CAMERA_ID_PATTERN
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.model_facts import find_model_facts
from go2kin_core.formats.pose2d_formats import SHA256_PATTERN, Pose2d, Pose2dCamera, write_pose2d
from go2kin_core.formats.run_record import RunRecord, write_run_record
from go2kin_core.formats.video import read_video_info
from go2kin_core.methods.pose2d_methods import estimate_poses
from go2kin_core.pipeline.fingerprint import fingerprint
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.run_environment import command_output, distribution_version, git_state, now

STAGE = "pose2d"
# 0.2 (session 6b, 14 Dec 2026): boxes rebuilt between detector frames follow our rule (keypoints scoring at least
# box_keypoint_score, enlarged, clipped to the image; a pose with no box is dropped until the next detector frame).
# 0.1: rtmlib 0.0.16's pose_to_bbox (all keypoints, not clipped). Outputs at detection_interval 1 do not change.
SPEC_VERSION = "0.2"
OUTPUT_FILE = "pose2d.h5"
RECORD_FILE = "records/pose2d.json"

# Method parameters (defaults) and fixed values: DEFAULTS[STAGE] and FIXED[STAGE], in
# pipeline/method_parameters.py.

# Libraries whose version can change the result: in the fingerprint. Everything else in
# `software` (Python, NumPy, h5py, go2kin_core) is recorded only.
FINGERPRINT_LIBRARIES = ("rtmlib", "onnxruntime", "opencv", "av")

# Parameters left out of the fingerprint: model locations (URLs). The SHA-256 of each model
# file, in the fingerprint, already says which model ran; a URL would change the fingerprint
# when the same files are served from another address (self-hosted weights, TODO task 19).
FINGERPRINT_EXCLUDED_PARAMETERS = ("detector_model", "pose_model")


# ---------------------------------------------------------------------------------------------
# Frame results to the pose2d.h5 layout (the frame loop is methods/pose2d_methods.py)
# ---------------------------------------------------------------------------------------------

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
    image_size = (info["width"], info["height"])
    frames = estimate_poses(read_frames(video), detector, pose_model, detection_interval,
                            FIXED[STAGE]["box_expansion"]["value"], FIXED[STAGE]["box_keypoint_score"]["value"],
                            image_size)
    elapsed = time.perf_counter() - start
    return {
        "arrays": pad_detections(frames, n_keypoints),
        "image_size": image_size,
        "fps": info["fps"],
        "elapsed_s": elapsed,
        "providers": {"detector": list(detector_providers), "pose": list(pose_providers)},
    }


# ---------------------------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------------------------

def pose2d_parameters(config):
    """Validate the config dict; returns {name: {"value", "source"}} with source "default" or "user"."""
    config = {} if config is None else dict(config)
    defaults = DEFAULTS[STAGE]
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError(f"pose2d config: unknown keys {unknown} (allowed: {sorted(defaults)})")
    parameters = {name: {"value": config.get(name, default), "source": "user" if name in config else "default"}
                  for name, default in defaults.items()}
    interval = parameters["detection_interval"]["value"]
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise ValueError(f"pose2d config: detection_interval must be an integer >= 1, got {interval!r}")
    for name in ("detector_model", "pose_model"):
        if not isinstance(parameters[name]["value"], str) or not parameters[name]["value"]:
            raise ValueError(f"pose2d config: {name} must be a non-empty string (model URL)")
    return parameters


def gpu_info(device):
    """(name, driver version) of the GPU a "cuda" / "cuda:<id>" device runs on, from nvidia-smi;
    (None, None) on CPU or if nvidia-smi is not available."""
    if not device.startswith("cuda"):
        return None, None
    index = int(device.split(":")[1]) if ":" in device else 0
    out = command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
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

    commit, dirty = git_state()
    return {
        "go2kin_core": go2kin_core.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "av": av.__version__,
        "rtmlib": distribution_version("rtmlib"),
        "onnxruntime": onnxruntime.__version__,
        "opencv": cv2.__version__,
        # Which packages provide the onnxruntime and cv2 modules (both pairs share one folder).
        "onnxruntime_distributions": {name: distribution_version(name) for name in ("onnxruntime", "onnxruntime-gpu")
                                      if distribution_version(name) is not None},
        "opencv_distributions": {name: distribution_version(name) for name in
                                 ("opencv-python", "opencv-contrib-python")},
    }


def pose2d_fingerprint(video_hashes, parameters, fixed, model_hashes, software):
    """Fingerprint of a pose2d run: video hashes, parameter values (not their source) except
    FINGERPRINT_EXCLUDED_PARAMETERS, fixed values (not their source), SPEC_VERSION, model file
    hashes, and FINGERPRINT_LIBRARIES only.

    fixed : name -> {"value", "source"}, as recorded under `fixed` (the run passes FIXED[STAGE])
    """
    return fingerprint(
        input_hashes=dict(video_hashes),
        parameters={name: p["value"] for name, p in parameters.items()
                    if name not in FINGERPRINT_EXCLUDED_PARAMETERS},
        fixed={name: f["value"] for name, f in fixed.items()},
        spec_version=SPEC_VERSION,
        model_hashes=dict(model_hashes),
        library_versions={name: software[name] for name in FINGERPRINT_LIBRARIES},
    )


def poses_without_box(n_detections, detection_interval):
    """Poses given no box between detector frames (ours), from the detection counts alone.

    On a frame f that is not a detector frame (f % detection_interval != 0), each pose of frame
    f - 1 gives one detection or none (estimate_poses), so n[f - 1] - n[f] poses got no box.

    n_detections       : int (F,), detections per frame
    detection_interval : int >= 1, frames
    returns            : int, poses dropped over the video; 0 at detection_interval 1
    """
    n = np.asarray(n_detections, dtype=np.int64)
    between = np.arange(1, len(n)) % detection_interval != 0              # frames 1 .. F-1
    return int(np.sum((n[:-1] - n[1:])[between]))


def camera_qa(arrays, elapsed_s, detection_interval):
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
        "poses_without_box": poses_without_box(n, detection_interval),
        "keypoints_nan_low_score": int(np.count_nonzero(scores <= 0)),
        "mean_keypoint_score": float(scores.mean()) if scores.size else None,
        "throughput_fps": float(F / elapsed_s) if elapsed_s > 0 else None,
    }


def _check_videos(videos, video_hashes):
    if not videos:
        raise ValueError("pose2d: no videos")
    paths = {}
    for cam_id, path in videos.items():
        if not isinstance(cam_id, str) or not CAMERA_ID_PATTERN.match(cam_id):
            raise ValueError(f"pose2d: camera ID {cam_id!r} does not match ^cam\\d{{2}}$")
        path = Path(path)
        if not path.is_absolute():
            raise ValueError(f"pose2d: {cam_id}: video path must be absolute, got {path}")
        if not path.is_file():
            raise ValueError(f"pose2d: {cam_id}: video {path} not found")
        paths[cam_id] = path
    if video_hashes is not None:
        if set(video_hashes) != set(videos):
            raise ValueError(f"pose2d: video_hashes has cameras {sorted(video_hashes)}, videos has {sorted(videos)}")
        for cam_id, value in video_hashes.items():
            if not isinstance(value, str) or not SHA256_PATTERN.match(value):
                raise ValueError(f"pose2d: video_hashes[{cam_id!r}] is not 64 lower-case hexadecimal characters")
    return paths


def _video_hashes(paths, video_hashes):
    """The given video hashes, or the SHA-256 of each video file."""
    return dict(video_hashes) if video_hashes is not None else {c: sha256_file(p) for c, p in paths.items()}


def _fingerprint_and_models(hashes, parameters, software, resolve):
    """Resolve both models and compute the fingerprint; used by the run and by pose2d_run_fingerprint alike.

    returns : (fingerprint, {"detector": (path, facts), "pose": (path, facts)})
    """
    models = {"detector": resolve(parameters["detector_model"]["value"], "detector"),
              "pose": resolve(parameters["pose_model"]["value"], "pose")}
    value = pose2d_fingerprint(hashes, parameters, FIXED[STAGE],
                               {role: facts.sha256 for role, (_, facts) in models.items()}, software)
    return value, models


def pose2d_run_fingerprint(videos, output_dir, config, video_hashes=None):
    """The fingerprint pose2d_run would record for these arguments, without running the stage.

    Resolves the two model files (cache or download) to read their hashes, as the run does.
    Arguments as in pose2d_run; output_dir is not used (pose2d reads nothing in the run folder)
    and is kept so that every stage's fingerprint function has the same arguments.
    returns : str, "sha256:" + 64 hex characters
    """
    return _pose2d_run_fingerprint(videos, output_dir, config, video_hashes, resolve=resolve_model)


def _pose2d_run_fingerprint(videos, output_dir, config, video_hashes, resolve):
    """pose2d_run_fingerprint with the model resolver as an argument (tests pass a fake)."""
    parameters = pose2d_parameters(config)
    paths = _check_videos(videos, video_hashes)
    return _fingerprint_and_models(_video_hashes(paths, video_hashes), parameters, software_versions(), resolve)[0]


def pose2d_run(videos, output_dir, config, device="cuda", workers=None, video_hashes=None):
    """Run the pose2d stage: 2D pose on every frame of every camera, the detector every detection_interval frames.

    videos       : dict camera ID -> absolute path of the video
    output_dir   : absolute path of the run folder, created if missing; its name is the record's run_id. The stage
                   writes pose2d.h5 and records/pose2d.json there, and refuses if either already exists; other
                   files in the folder are left alone
    config       : dict with any of detection_interval (default 4), detector_model, pose_model
                   (model URLs, default the models v1 ran); None = all defaults
    device       : "cuda" (default; raises if CUDA is not active) or "cpu"; recorded, not fingerprinted
    workers      : number of worker processes, one camera each at a time; default one per video
    video_hashes : optional dict camera ID -> SHA-256 of each video, to skip rehashing
    returns      : the RunRecord written. If the run fails (any camera, or any step after
                   it, up to writing the record): a "failed" record is written, no
                   pose2d.h5 is left, and the error is raised.
    """
    return _pose2d_run(videos, output_dir, config, device, workers, video_hashes,
                       resolve=resolve_model, build=build_model)


def _pose2d_run(videos, output_dir, config, device, workers, video_hashes, resolve, build):
    """pose2d_run with the model resolver and builder as arguments (tests pass fakes)."""
    started = now()
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        raise ValueError(f"pose2d: output_dir must be absolute, got {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"pose2d: output_dir {output_dir} exists and is not a folder")
    for name in (OUTPUT_FILE, RECORD_FILE):
        if (output_dir / name).exists():
            raise ValueError(f"pose2d: {output_dir / name} already exists; not overwriting")
    parameters = pose2d_parameters(config)
    paths = _check_videos(videos, video_hashes)
    if workers is None:
        workers = len(paths)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"pose2d: workers must be an integer >= 1, got {workers!r}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "records").mkdir(exist_ok=True)

    run_id = output_dir.name                        # the run ID is the name of the run folder
    software = software_versions()
    warnings, qa, models_record, outputs = [], {}, {}, {}
    fingerprint_value = None
    gpu, driver = gpu_info(device)
    execution = {"device": device, "gpu": gpu, "driver": driver, "workers": workers, "start_method": "spawn",
                 "providers": {}}
    hashes = {}
    try:
        hashes = _video_hashes(paths, video_hashes)
        fingerprint_value, models = _fingerprint_and_models(hashes, parameters, software, resolve)
        models_record = {role: {"facts_file": facts.facts_file, **facts.data} for role, (_, facts) in models.items()}
        pose_facts = models["pose"][1]
        keypoint_names = list(pose_facts.data["keypoint_names"]["value"])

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
            raise RuntimeError(f"pose2d failed for {sorted(errors)}: " + "; ".join(warnings)) from first

        cameras = {}
        for cam_id, result in results.items():
            arrays = result["arrays"]
            qa[cam_id] = camera_qa(arrays, result["elapsed_s"], parameters["detection_interval"]["value"])
            execution["providers"][cam_id] = result["providers"]
            arrays["keypoints"] = mask_low_score_keypoints(arrays["keypoints"], arrays["keypoint_scores"])
            cameras[cam_id] = Pose2dCamera(image_size=result["image_size"], fps=result["fps"],
                                           video_sha256=hashes[cam_id], video_file=paths[cam_id].name, **arrays)
        pose2d = Pose2d(keypoint_set=pose_facts.data["keypoint_set"], keypoint_names=keypoint_names,
                        cameras=cameras)
        write_pose2d(output_dir / OUTPUT_FILE, pose2d)
        outputs = {"pose2d": {"file": OUTPUT_FILE, "sha256": sha256_file(output_dir / OUTPUT_FILE)}}
        record = _record(run_id, "completed", started, paths, hashes, outputs, parameters, models_record, software,
                         execution, fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
    except BaseException as exc:
        if not warnings:
            warnings.append(f"{type(exc).__name__}: {exc}")
        # A failed run leaves no output beside its record. pose2d.h5 did not exist on entry
        # (checked above, before the try), so this file can only be this run's.
        outputs = {}
        (output_dir / OUTPUT_FILE).unlink(missing_ok=True)
        record = _record(run_id, "failed", started, paths, hashes, outputs, parameters, models_record, software,
                         execution, fingerprint_value, warnings, qa)
        write_run_record(output_dir / RECORD_FILE, record)
        raise
    return record


def _record(run_id, status, started, paths, hashes, outputs, parameters, models, software, execution,
            fingerprint_value, warnings, qa):
    finished = now()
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
        fixed=FIXED[STAGE],
        models=models,
        software=software,
        execution=execution,
        warnings=warnings,
        qa=qa,
    )
