"""The pipeline runner: runs a trial through the stages, in order, inside one run folder.

A run folder holds everything one processing run read and wrote; its name is the run ID
(docs/formats/run_folder.md). The caller chooses the folder; the core knows nothing above it.

    process_trial(videos, calibration, sync, output_dir, config=None, models=None, ...)   run the stages
    seed_run(new_run, from_run)                                               start from an earlier run
    new_run_id()                                                              a run ID for now

STAGES is the pipeline: one ordered list of Stage entries.
"""

import logging
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from go2kin_core.formats.calibration import read_calibration
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.run_record import read_run_record
from go2kin_core.formats.sync import read_sync
from go2kin_core.formats.ik_scale_formats import OUTPUT_FILES as MODEL_OUTPUT_FILES
from go2kin_core.formats.ik_scale_formats import RECORD_FILE as MODEL_RECORD_FILE
from go2kin_core.pipeline import ids_stage, ik_stage, pose2d_stage, pose3d_filt_stage, pose3d_stage
from go2kin_core.pipeline.config import load_config, validate_config
from go2kin_core.pipeline.ids_stage import ids_run, ids_run_fingerprint
from go2kin_core.pipeline.ik_stage import ik_check_models, ik_run, ik_run_fingerprint
from go2kin_core.pipeline.pose2d_stage import pose2d_run, pose2d_run_fingerprint
from go2kin_core.pipeline.pose3d_filt_stage import pose3d_filt_run, pose3d_filt_run_fingerprint
from go2kin_core.pipeline.pose3d_stage import pose3d_run, pose3d_run_fingerprint

logger = logging.getLogger(__name__)

# Input files a stage may read. A file given to process_trial is frozen as inputs/<name>.json.
INPUT_FILES = ("calibration", "sync")
INPUTS_FOLDER = "inputs"
# Model folders given to process_trial are frozen as inputs/models/person<p>/, their three files byte for byte.
MODELS_FOLDER = "models"
MODEL_FILES = tuple(MODEL_OUTPUT_FILES.values()) + (MODEL_RECORD_FILE,)


@dataclass(frozen=True)
class Stage:
    """One entry of the pipeline.

    name        : the stage's name; also the name of its config section
    output_file : its output file, relative to the run folder (e.g. "pose2d.h5")
    record_file : its run record, relative to the run folder (e.g. "records/pose2d.json")
    reads       : the input files it reads, out of INPUT_FILES
    fingerprint : function(videos, output_dir, config, video_hashes, **inputs) -> its fingerprint, without running
    run         : function(videos, output_dir, config, device, workers, video_hashes, **inputs) -> RunRecord;
                  writes output_file and record_file, or on failure a failed record, then raises
    check_models: None, or function(models, config) -> {person row: Path} for a stage that takes the scaled
                  models: it checks process_trial's `models` before anything is written. Such a stage is
                  "not run" when no model is given, and is called with inputs["models"] = {person row:
                  absolute path of the frozen copy}
    extra_folder: None, or a folder of the run folder that holds the stage's other files; it is removed
                  with output_file and record_file, and seed_run copies it with them

    Both functions are called with keywords. `config` is the stage's config section (the user's
    overrides only, {} for none); `inputs` holds, for each name in `reads`, the absolute path of
    its frozen copy in the run folder, never the file passed to process_trial.
    """

    name: str
    output_file: str
    record_file: str
    reads: tuple
    fingerprint: Callable
    run: Callable
    check_models: Callable | None = None
    extra_folder: str | None = None


STAGES = (
    Stage(name=pose2d_stage.STAGE, output_file=pose2d_stage.OUTPUT_FILE, record_file=pose2d_stage.RECORD_FILE,
          reads=(), fingerprint=pose2d_run_fingerprint, run=pose2d_run),
    Stage(name=ids_stage.STAGE, output_file=ids_stage.OUTPUT_FILE, record_file=ids_stage.RECORD_FILE,
          reads=("calibration", "sync"), fingerprint=ids_run_fingerprint, run=ids_run),
    Stage(name=pose3d_stage.STAGE, output_file=pose3d_stage.OUTPUT_FILE, record_file=pose3d_stage.RECORD_FILE,
          reads=("calibration",), fingerprint=pose3d_run_fingerprint, run=pose3d_run),
    Stage(name=pose3d_filt_stage.STAGE, output_file=pose3d_filt_stage.OUTPUT_FILE,
          record_file=pose3d_filt_stage.RECORD_FILE, reads=(), fingerprint=pose3d_filt_run_fingerprint,
          run=pose3d_filt_run),
    Stage(name=ik_stage.STAGE, output_file=ik_stage.OUTPUT_FILE, record_file=ik_stage.RECORD_FILE, reads=(),
          fingerprint=ik_run_fingerprint, run=ik_run, check_models=ik_check_models,
          extra_folder=ik_stage.EXTRA_FOLDER),
)


def new_run_id():
    """Run ID for a run started now: local time, format YYYY-MM-DDTHH-MM-SS (e.g. 2026-12-09T14-05-12).

    The format the app uses for run folder names. The core does not enforce it: any folder
    name is a valid run ID (tests and regression runs use descriptive names).
    """
    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


# ---------------------------------------------------------------------------------------------
# process_trial
# ---------------------------------------------------------------------------------------------

def process_trial(videos, calibration, sync, output_dir, config=None, models=None, device="cuda", workers=None,
                  video_hashes=None, force_from=None, stop_after=None):
    """Run a trial through the pipeline in one run folder, skipping the stages that are current.

    videos       : dict camera ID -> absolute path of the video
    calibration  : absolute path of calibration.json, or None if no stage that runs reads it
    sync         : absolute path of sync.json, or None if no stage that runs reads it
    output_dir   : absolute path of the run folder, created if missing; its name is the run ID
    config       : path of config.json, a dict with the same content, or None (all defaults)
    models       : dict person row (int) -> absolute path of a model folder written by ik_scale_model, or
                   None. Each folder is checked and frozen as inputs/models/person<p>/; the ik stage solves
                   the persons given in this call, from the frozen copies. None: ik is "not run"
    device       : "cuda" (default) or "cpu", handed to the stages; recorded, never fingerprinted
    workers      : worker processes, handed to the stages; recorded, never fingerprinted
    video_hashes : optional dict camera ID -> SHA-256 of each video; computed once if absent
    force_from   : optional stage name; that stage runs even if it could be skipped
    stop_after   : optional stage name; run up to and including it (default: every stage)
    returns      : dict stage name -> {"outcome": "skipped" | "ran" | "not run",
                                       "reason": why it ran, or "no model given" for a stage that
                                                 needs models (None otherwise),
                                       "record": its RunRecord, None if it has none},
                   in pipeline order

    Everything the stages up to stop_after need is checked before anything is written
    (docs/formats/run_folder.md). A stage is skipped when its output file exists, its record is
    "completed", the record's fingerprint equals the one computed now and the output file's
    SHA-256 equals the recorded one; otherwise it runs, and so does every later stage. If a
    stage fails, its failed record is written and the error is raised; calling again with the
    same arguments resumes from that stage.
    """
    return _process_trial(videos, calibration, sync, output_dir, config, device, workers, video_hashes,
                          force_from, stop_after, stages=STAGES, models=models)


def _process_trial(videos, calibration, sync, output_dir, config, device, workers, video_hashes,
                   force_from, stop_after, stages, models=None):
    """process_trial with the stage list as an argument (tests pass a longer one)."""
    # --- up-front checks: nothing is written until they all pass ---
    last = _check_stage_names(stages, force_from, stop_after)
    _check_force_from_has_models(stages, force_from, models)
    in_scope = stages[:last + 1]
    user_config = load_config(config)
    validate_config(user_config)
    output_dir = Path(output_dir)
    given = {name: Path(path) for name, path in (("calibration", calibration), ("sync", sync)) if path is not None}
    _check_paths(videos, output_dir, given)
    _check_inputs(videos, given, in_scope)
    frozen = {name: output_dir / INPUTS_FOLDER / f"{name}.json" for name in INPUT_FILES}
    to_freeze = _check_frozen_inputs(given, frozen)
    given_models = _check_models(stages, models, user_config, output_dir)
    hashes = dict(video_hashes) if video_hashes is not None else {c: sha256_file(p) for c, p in videos.items()}

    # --- the run folder and its frozen inputs ---
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in to_freeze:
        _copy_file(given[name], frozen[name])
    frozen_models = {}
    for person, folder in given_models.items():
        frozen_models[person] = _model_copy(output_dir, person)
        for name in MODEL_FILES:
            if not (frozen_models[person] / name).exists():
                _copy_file(folder / name, frozen_models[person] / name)

    # --- the stages ---
    results, earlier_ran = {}, False
    for i, stage in enumerate(stages):
        record_path = output_dir / stage.record_file
        if i > last:
            results[stage.name] = {"outcome": "not run", "reason": None, "record": _read_record(record_path)}
            logger.info("%s: not run (after stop_after %s)", stage.name, stop_after)
            continue
        inputs = {name: frozen[name] for name in stage.reads}
        if stage.check_models is not None:
            if models is None:
                results[stage.name] = {"outcome": "not run", "reason": "no model given",
                                       "record": _read_record(record_path)}
                logger.info("%s: not run (no model given)", stage.name)
                continue
            inputs["models"] = dict(frozen_models)
        section = user_config.get(stage.name, {})
        if earlier_ran:
            reason = "an earlier stage ran"
        elif stage.name == force_from:
            reason = "forced"
        else:
            reason = _reason_to_run(stage, output_dir, lambda: stage.fingerprint(
                videos=videos, output_dir=output_dir, config=section, video_hashes=hashes, **inputs))
        if reason is None:
            results[stage.name] = {"outcome": "skipped", "reason": None, "record": _read_record(record_path)}
            logger.info("%s: skipped", stage.name)
            continue
        if not earlier_ran:                       # nothing downstream of a rerun may look current
            _remove_stage_files(stages[i:], output_dir)
            earlier_ran = True
        logger.info("%s: starting (%s)", stage.name, reason)
        try:
            record = stage.run(videos=videos, output_dir=output_dir, config=section, device=device,
                               workers=workers, video_hashes=hashes, **inputs)
        except BaseException as exc:
            logger.error("%s: failed (ran because: %s): %s: %s", stage.name, reason, type(exc).__name__, exc)
            raise
        results[stage.name] = {"outcome": "ran", "reason": reason, "record": record}
        logger.info("%s: ran (%s)", stage.name, reason)
    return results


def _check_stage_names(stages, force_from, stop_after):
    """Index of the last stage in scope; ValueError for an unknown name or force_from after stop_after."""
    names = [stage.name for stage in stages]
    for argument, value in (("stop_after", stop_after), ("force_from", force_from)):
        if value is not None and value not in names:
            raise ValueError(f"process_trial: {argument} {value!r} is not a stage (stages: {names})")
    last = names.index(stop_after) if stop_after is not None else len(names) - 1
    if force_from is not None and names.index(force_from) > last:
        raise ValueError(f"process_trial: force_from {force_from!r} comes after stop_after {stop_after!r} "
                         f"(stages: {names})")
    return last


def _check_paths(videos, output_dir, given):
    """Absolute paths: the run folder (not a file), every video and every input file given (existing files)."""
    if not output_dir.is_absolute():
        raise ValueError(f"process_trial: output_dir must be absolute, got {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"process_trial: output_dir {output_dir} exists and is not a folder")
    if not videos:
        raise ValueError("process_trial: no videos")
    files = [(f"video {cam_id}", Path(path)) for cam_id, path in videos.items()] + list(given.items())
    for what, path in files:
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"process_trial: {what}: {path} is not an absolute path to an existing file")


def _check_inputs(videos, given, in_scope):
    """For each input file a stage in scope reads: given, readable, and holding every camera of `videos`.

    An input file that no stage in scope reads is not required and not checked.
    """
    for name in INPUT_FILES:
        readers = [stage.name for stage in in_scope if name in stage.reads]
        if not readers:
            continue
        if name not in given:
            raise ValueError(f"process_trial: stage {readers[0]} reads {name}.json, but {name} is None")
        if name == "calibration":
            cameras = set(read_calibration(given[name]).cameras)
        else:
            sync = read_sync(given[name])
            if sync.status != "synced":
                raise ValueError(f"process_trial: sync.json has status {sync.status!r} and holds no offsets; "
                                 f"stage {readers[0]} needs them ({given[name]})")
            cameras = set(sync.offsets_s)
        missing = sorted(set(videos) - cameras)
        if missing:
            raise ValueError(f"process_trial: cameras {missing} are not in {name}.json ({given[name]})")


def _check_frozen_inputs(given, frozen):
    """Names of the given input files not yet frozen; ValueError if one differs from its frozen copy."""
    to_freeze = []
    for name, path in given.items():
        if not frozen[name].exists():
            to_freeze.append(name)
        elif sha256_file(frozen[name]) != sha256_file(path):
            raise ValueError(f"process_trial: {path} differs from this run's frozen {name}.json ({frozen[name]}). "
                             "A run has one calibration and one sync; a changed file needs a new run.")
    return to_freeze


def _check_force_from_has_models(stages, force_from, models):
    """force_from may not name a stage that takes models when no model is given."""
    for stage in stages:
        if stage.name == force_from and stage.check_models is not None and models is None:
            raise ValueError(f"process_trial: force_from {force_from!r} names a stage that needs models, "
                             "but models is None")


def _model_copy(output_dir, person):
    """Folder of the frozen copy of person `person`'s model folder: inputs/models/person<p>/."""
    return output_dir / INPUTS_FOLDER / MODELS_FOLDER / f"person{person}"


def _check_models(stages, models, user_config, output_dir):
    """Check the models given, and that each matches its frozen copy if there is one; returns {row: folder}.

    The models are checked by the stage that takes them (its check_models), whether or not it is in scope,
    as an input file is frozen whether or not a stage that runs reads it. {} when models is None.
    """
    if models is None:
        return {}
    takers = [stage for stage in stages if stage.check_models is not None]
    if not takers:
        raise ValueError("process_trial: models given, but no stage takes models")
    checked = takers[0].check_models(models, user_config.get(takers[0].name, {}))
    for person, folder in checked.items():
        copy = _model_copy(output_dir, person)
        if not copy.exists():
            continue
        for name in MODEL_FILES:
            if not (copy / name).is_file() or sha256_file(copy / name) != sha256_file(folder / name):
                raise ValueError(f"process_trial: the model folder {folder} given for person {person} differs from "
                                 f"this run's frozen copy ({copy}, file {name}). A run has one model per person; "
                                 "another model needs a new run.")
    return checked


def _copy_file(source, destination):
    """Byte-for-byte copy, through a temporary file so a partial copy never takes the final name."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _read_record(path):
    """The RunRecord at `path`, or None if it is missing or unreadable."""
    try:
        return read_run_record(path)
    except (OSError, ValueError):
        return None


def _recorded_sha256(record, output_file):
    """SHA-256 the record gives for its output file of this name; None if it names none."""
    for entry in record.outputs.values():
        if entry.get("file") == Path(output_file).name:
            return entry["sha256"]
    return None


def _reason_to_run(stage, output_dir, fingerprint_now):
    """None if the stage can be skipped, else the first skip condition that fails.

    fingerprint_now : function () -> the stage's fingerprint for this call (computed only if reached)
    """
    output = output_dir / stage.output_file
    if not output.is_file():
        return "no output file"
    record = _read_record(output_dir / stage.record_file)
    if record is None or record.status != "completed":
        return "record missing or not completed"
    if record.fingerprint != fingerprint_now():
        return "fingerprint differs"
    if sha256_file(output) != _recorded_sha256(record, stage.output_file):
        return "output file changed since its record"
    return None


# ---------------------------------------------------------------------------------------------
# seed_run
# ---------------------------------------------------------------------------------------------

def seed_run(new_run, from_run):
    """Start a new run folder from a copy of an earlier run's current stage outputs.

    new_run  : absolute path of a run folder that does not exist or is empty; created
    from_run : absolute path of an existing run folder; never modified
    returns  : list of the names of the stages copied, in pipeline order

    For each stage in pipeline order, while its record in from_run is "completed" and its
    output file's SHA-256 matches the record, the output file and the record are copied byte
    for byte, with the stage's extra folder if it has one (ik_opensim/). Copying stops at the first
    stage that is missing, failed or altered. inputs/ is not copied: process_trial then freezes the
    files and the models it is given. A copied record keeps its
    run_id (the run that computed the stage), so it differs from new_run's name.
    """
    return _seed_run(new_run, from_run, stages=STAGES)


def _seed_run(new_run, from_run, stages):
    """seed_run with the stage list as an argument (tests pass a longer one)."""
    new_run, from_run = Path(new_run), Path(from_run)
    for name, path in (("new_run", new_run), ("from_run", from_run)):
        if not path.is_absolute():
            raise ValueError(f"seed_run: {name} must be absolute, got {path}")
    if not from_run.is_dir():
        raise ValueError(f"seed_run: from_run {from_run} is not a folder")
    if new_run.exists() and (not new_run.is_dir() or any(new_run.iterdir())):
        raise ValueError(f"seed_run: new_run {new_run} exists and is not an empty folder")
    new_run.mkdir(parents=True, exist_ok=True)
    copied = []
    for stage in stages:
        output = from_run / stage.output_file
        record = _read_record(from_run / stage.record_file)
        if (record is None or record.status != "completed" or not output.is_file()
                or sha256_file(output) != _recorded_sha256(record, stage.output_file)):
            break
        for name in (stage.output_file, stage.record_file):
            _copy_file(from_run / name, new_run / name)
        if stage.extra_folder is not None and (from_run / stage.extra_folder).is_dir():
            shutil.copytree(from_run / stage.extra_folder, new_run / stage.extra_folder)
        copied.append(stage.name)
    return copied


def _remove_stage_files(stages, output_dir):
    """Remove the output file, the record and the extra folder of each of these stages from the run folder,
    if present."""
    for stage in stages:
        (output_dir / stage.output_file).unlink(missing_ok=True)
        (output_dir / stage.record_file).unlink(missing_ok=True)
        if stage.extra_folder is not None:
            shutil.rmtree(output_dir / stage.extra_folder, ignore_errors=True)
