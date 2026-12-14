"""CPU smoke test of the pose2d stage with the real models, on the first frames of each camera of one trial.

Loads both models through the stage's normal loader (rtmlib download_checkpoint, facts file
found by SHA-256, session shape check) on the CPU, runs estimate_poses at the default
detection_interval on the first N frames of every camera, masks low-score keypoints, writes pose2d.h5 with
write_pose2d to a temporary folder, reads it back with read_pose2d, and prints per
camera the detections per frame and the mean keypoint score. pose2d_run's orchestration
(workers, run record) is covered by the unit tests; this checks only that the real
models, the facts files and the writer work together.

The trial folder is one converted by the v1 adapter: the videos and their SHA-256
are taken from its adapter_record.json.

Usage (go2kin-core env):
    python tools/pose2d_smoke.py --trial-dir <regression dir>/P01_test_new_sync [--frames 20]
"""

import argparse
import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from go2kin_core.formats.pose2d_formats import Pose2d, Pose2dCamera, read_pose2d, write_pose2d
from go2kin_core.formats.video import read_video_info
from go2kin_core.methods.pose2d_methods import estimate_poses
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.pose2d_stage import (
    load_model,
    mask_low_score_keypoints,
    pad_detections,
    read_frames,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial-dir", required=True, type=Path, help="converted trial folder (absolute path)")
    parser.add_argument("--frames", type=int, default=20, help="frames per camera (default 20)")
    args = parser.parse_args(argv)
    trial_dir = args.trial_dir.resolve()
    record = json.loads((trial_dir / "adapter_record.json").read_text(encoding="utf-8"))

    defaults = DEFAULTS["pose2d"]
    detector, det_providers, det_facts = load_model(defaults["detector_model"], "detector", "cpu")
    pose_model, pose_providers, pose_facts = load_model(defaults["pose_model"], "pose", "cpu")
    print(f"detector: {det_facts.file} sha256 {det_facts.sha256[:12]}... providers {det_providers}")
    print(f"pose:     {pose_facts.file} sha256 {pose_facts.sha256[:12]}... providers {pose_providers}")
    names = pose_facts.data["keypoint_names"]["value"]

    cameras = {}
    for cam_id, cam in record["cameras"].items():
        video = trial_dir / cam["output_video"]
        info = read_video_info(video)
        start = time.perf_counter()
        frames = estimate_poses(itertools.islice(read_frames(video), args.frames), detector, pose_model,
                                defaults["detection_interval"], FIXED["pose2d"]["box_expansion"]["value"],
                                FIXED["pose2d"]["box_keypoint_score"]["value"], (info["width"], info["height"]))
        elapsed = time.perf_counter() - start
        arrays = pad_detections(frames, len(names))
        arrays["keypoints"] = mask_low_score_keypoints(arrays["keypoints"], arrays["keypoint_scores"])
        cameras[cam_id] = Pose2dCamera(image_size=(info["width"], info["height"]), fps=info["fps"],
                                       video_sha256=cam["sha256"], video_file=video.name, **arrays)
        print(f"{cam_id}: {len(frames)} frames ({info['width']}x{info['height']}) in {elapsed:.1f} s "
              f"({len(frames) / elapsed:.2f} frames/s)")

    pose2d = Pose2d(keypoint_set=pose_facts.data["keypoint_set"], keypoint_names=list(names), cameras=cameras)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pose2d.h5"
        write_pose2d(path, pose2d)
        size = path.stat().st_size
        back = read_pose2d(path)
    print(f"pose2d.h5 written and read back: {size} bytes, keypoint_set {back.keypoint_set}, "
          f"{len(back.keypoint_names)} keypoints")
    for cam_id, cam in back.cameras.items():
        n = cam.n_detections
        filled = np.arange(cam.max_detections)[None, :] < n[:, None]
        scores = cam.keypoint_scores[filled]
        nan_low = int(np.count_nonzero(np.isnan(cam.keypoints[filled][..., 0])))
        mean = f"{scores.mean():.3f}" if scores.size else "n/a"
        print(f"{cam_id}: detections per frame {n.tolist()}; mean keypoint score {mean}; "
              f"keypoints with score <= 0 (NaN) {nan_low}; D = {cam.max_detections}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
