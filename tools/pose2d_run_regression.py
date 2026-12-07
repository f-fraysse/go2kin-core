"""Run the pose2d stage on the converted regression trials, one trial at a time, with a log file per run.

Reads <regression dir>/regression_index.json. For each trial (all, or those named with
--trials) it calls pose2d_run on the trial's converted videos, with the video SHA-256 values
from the trial's adapter_record.json, and writes to

    <regression dir>/<trial>/runs/<run_id>/      pose2d.h5 and records/pose2d.json (from pose2d_run)
    <regression dir>/<trial>/runs/<run_id>.log   this tool's log of the run

The log sits beside the run folder because pose2d_run needs an empty output folder. Trial
folders are found as <regression dir>/<trial name>, never through the absolute paths
stored in the index (they come from the machine that built it). An existing run folder
or log is never overwritten.

Regression tooling, not part of the package. Usage (go2kin-core env):
    python tools/pose2d_run_regression.py --regression-dir <dir> --detection-interval 4 --run-id pose2d_interval4
        [--trials walk_001 P01_180COD_001] [--device cuda] [--workers 4]
"""

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

from go2kin_core.pipeline.pose2d_stage import pose2d_run


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def trial_inputs(trial_dir):
    """Videos (camera ID -> absolute path) and their SHA-256 from a trial's adapter_record.json."""
    record = load_json(trial_dir / "adapter_record.json")
    videos, hashes = {}, {}
    for cam_id, cam in record["cameras"].items():
        path = (trial_dir / cam["output_video"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{cam_id}: video {path} not found")
        videos[cam_id] = path
        hashes[cam_id] = cam["sha256"]
    return videos, hashes


def make_logger(log_path):
    logger = logging.getLogger(f"pose2d_regression.{log_path}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def close_logger(logger):
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def run_trial(regression_dir, trial, detection_interval, run_id, device, workers):
    """Run the pose2d stage on one trial; returns True if the run completed. Never overwrites a run."""
    trial_dir = regression_dir / trial
    runs_dir = trial_dir / "runs"
    output_dir = runs_dir / run_id
    log_path = runs_dir / f"{run_id}.log"
    if output_dir.exists() or log_path.exists():
        raise FileExistsError(f"{trial}: {output_dir} or {log_path} already exists; not overwriting")
    runs_dir.mkdir(exist_ok=True)

    logger = make_logger(log_path)
    try:
        logger.info(f"trial {trial}, run_id {run_id}, detection_interval {detection_interval}, "
                    f"device {device}, workers {workers}")
        logger.info(f"output folder {output_dir}")
        videos, hashes = trial_inputs(trial_dir)
        for cam_id, path in videos.items():
            logger.info(f"{cam_id}: {path} sha256 {hashes[cam_id]}")
        record = pose2d_run(videos, output_dir, {"detection_interval": detection_interval},
                        device=device, workers=workers, video_hashes=hashes)
    except Exception:
        logger.error("run failed:\n" + traceback.format_exc())
        record_path = output_dir / "records" / "pose2d.json"
        if record_path.exists():
            logger.error(f"failed run record: {record_path}")
        logger.info("status failed")
        close_logger(logger)
        return False

    logger.info(f"duration {record.duration_s:.1f} s; fingerprint {record.fingerprint}")
    logger.info(f"gpu {record.execution['gpu']}, driver {record.execution['driver']}")
    for cam_id, providers in record.execution["providers"].items():
        logger.info(f"{cam_id}: providers {providers}")
    for cam_id, qa in record.qa.items():
        logger.info(f"{cam_id}: qa {json.dumps(qa)}")
    for warning in record.warnings:
        logger.warning(warning)
    logger.info(f"status {record.status}")
    close_logger(logger)
    return record.status == "completed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regression-dir", required=True, type=Path, help="folder holding regression_index.json")
    parser.add_argument("--detection-interval", required=True, type=int, help="pose2d detection_interval (frames)")
    parser.add_argument("--run-id", required=True, help="name of the run folder under <trial>/runs/")
    parser.add_argument("--trials", nargs="+", help="trial names (default: every trial in the index)")
    parser.add_argument("--device", default="cuda", help='"cuda" (default), "cuda:<id>" or "cpu"')
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: one per video)")
    args = parser.parse_args(argv)

    regression_dir = args.regression_dir.resolve()
    index = load_json(regression_dir / "regression_index.json")
    trials = args.trials or list(index["trials"])
    for trial in trials:
        entry = index["trials"].get(trial)
        if entry is None:
            parser.error(f"{trial} is not in regression_index.json")
        if entry["status"] != "ok":
            parser.error(f"{trial}: conversion status {entry['status']!r} ({entry['error']})")
        if not (regression_dir / trial).is_dir():
            parser.error(f"{trial}: folder {regression_dir / trial} not found")

    for trial in trials:                      # one trial at a time; stop at the first failure
        if not run_trial(regression_dir, trial, args.detection_interval, args.run_id, args.device, args.workers):
            print(f"{trial}: run failed, stopping (see its log)", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
