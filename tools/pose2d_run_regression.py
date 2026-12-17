"""Run the pipeline (process_trial) on the converted regression trials, one trial at a time, with a log file per run.

Reads <regression dir>/regression_index.json. For each trial (all, or those named with
--trials) it calls process_trial on the trial's converted videos, calibration.json and
sync.json, with the video SHA-256 values from the trial's adapter_record.json, and writes to

    <regression dir>/<trial>/runs/<run name>/      the run folder (process_trial: inputs/, pose2d.h5 ... ik.h5, records/)
    <regression dir>/<trial>/runs/<run name>.log   this tool's log of the run, appended to on each call

The log sits beside the run folder so that the run folder holds only what the core wrote.
Calling the tool again with the same run name reuses the run folder: process_trial skips
every stage that is current and reruns the rest. Trial folders are found as
<regression dir>/<trial name>, never through the absolute paths stored in the index (they
come from the machine that built it).

--models names a JSON file {trial name: {person row: absolute path of a model folder written by
ik_scale_model}}; process_trial gets that trial's models (and runs the ik stage), the trials it
does not name get models=None (ik "not run").

Regression tooling, not part of the package. Usage (go2kin-core env):
    python tools/pose2d_run_regression.py --regression-dir <dir> --detection-interval 4 --run-id pose2d_interval4
        [--trials walk_001 P01_180COD_001] [--device cuda] [--workers 4] [--models models.json]
"""

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

from go2kin_core.pipeline.runner import process_trial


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
    for handler in (logging.FileHandler(log_path, mode="a", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def close_logger(logger):
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def run_trial(regression_dir, trial, detection_interval, run_id, device, workers, models=None):
    """Run the pipeline on one trial; returns True if every stage's record is completed."""
    trial_dir = regression_dir / trial
    runs_dir = trial_dir / "runs"
    output_dir = runs_dir / run_id
    log_path = runs_dir / f"{run_id}.log"
    runs_dir.mkdir(exist_ok=True)

    logger = make_logger(log_path)
    try:
        logger.info(f"trial {trial}, run_id {run_id}, detection_interval {detection_interval}, "
                    f"device {device}, workers {workers}, models {models}")
        logger.info(f"output folder {output_dir}" + (" (exists)" if output_dir.exists() else ""))
        videos, hashes = trial_inputs(trial_dir)
        for cam_id, path in videos.items():
            logger.info(f"{cam_id}: {path} sha256 {hashes[cam_id]}")
        results = process_trial(videos, trial_dir / "calibration.json", trial_dir / "sync.json", output_dir,
                                config={"pose2d": {"detection_interval": detection_interval}},
                                models=models, device=device, workers=workers, video_hashes=hashes)
    except Exception:
        logger.error("run failed:\n" + traceback.format_exc())
        for record_path in sorted((output_dir / "records").glob("*.json")):
            logger.error(f"run record: {record_path}")
        logger.info("status failed")
        close_logger(logger)
        return False

    for stage, result in results.items():
        logger.info(f"stage {stage}: {result['outcome']}" + (f" ({result['reason']})" if result["reason"] else ""))
    pose2d = results["pose2d"]["record"]
    logger.info(f"gpu {pose2d.execution['gpu']}, driver {pose2d.execution['driver']}")
    for cam_id, providers in pose2d.execution["providers"].items():
        logger.info(f"{cam_id}: providers {providers}")
    completed = True
    for stage, result in results.items():
        record = result["record"]
        if record is None:
            continue
        logger.info(f"{stage} record: run_id {record.run_id}, duration {record.duration_s:.1f} s; "
                    f"fingerprint {record.fingerprint}")
        if stage == "pose2d":
            for cam_id, qa in record.qa.items():
                logger.info(f"{cam_id}: qa {json.dumps(qa)}")
        else:
            logger.info(f"{stage}: qa {json.dumps(record.qa)}")
        for warning in record.warnings:
            logger.warning(f"{stage}: {warning}")
        logger.info(f"{stage}: status {record.status}")
        completed = completed and record.status == "completed"
    close_logger(logger)
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regression-dir", required=True, type=Path, help="folder holding regression_index.json")
    parser.add_argument("--detection-interval", required=True, type=int, help="pose2d detection_interval (frames)")
    parser.add_argument("--run-id", required=True, help="name of the run folder under <trial>/runs/")
    parser.add_argument("--trials", nargs="+", help="trial names (default: every trial in the index)")
    parser.add_argument("--device", default="cuda", help='"cuda" (default), "cuda:<id>" or "cpu"')
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: one per video)")
    parser.add_argument("--models", type=Path, default=None,
                        help="JSON file {trial: {person row: model folder}} (default: no models, ik not run)")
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

    models = {}
    if args.models is not None:
        for trial, rows in load_json(args.models.resolve()).items():
            if trial not in trials:
                parser.error(f"--models names {trial}, which is not among the trials run")
            models[trial] = {int(row): Path(folder) for row, folder in rows.items()}   # JSON keys are strings

    for trial in trials:                      # one trial at a time; stop at the first failure
        if not run_trial(regression_dir, trial, args.detection_interval, args.run_id, args.device, args.workers,
                         models.get(trial)):
            print(f"{trial}: run failed, stopping (see its log)", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
