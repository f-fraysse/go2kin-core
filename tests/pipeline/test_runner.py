"""process_trial and the skip rule, on a chain of two stages: pose2d with fake models, and a fake
second stage that reads the frozen calibration (or sync) and the pose2d output."""

import dataclasses
import functools
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from go2kin_core.formats.calibration import Calibration, Camera, read_calibration, write_calibration
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.pose2d_formats import read_pose2d
from go2kin_core.formats.run_record import RunRecord, read_run_record, write_run_record
from go2kin_core.formats.sync import Sync, read_sync, write_sync
from go2kin_core.pipeline import config as config_module
from go2kin_core.pipeline import ids_stage, pose2d_stage, runner
from go2kin_core.pipeline.fingerprint import fingerprint
from go2kin_core.pipeline.ids_stage import _ids_run, _ids_run_fingerprint, ids_run, ids_run_fingerprint
from go2kin_core.pipeline.pose2d_stage import _pose2d_run, _pose2d_run_fingerprint, pose2d_run, pose2d_run_fingerprint
from go2kin_core.pipeline.pose3d_filt_stage import pose3d_filt_run, pose3d_filt_run_fingerprint
from go2kin_core.pipeline.pose3d_stage import pose3d_run, pose3d_run_fingerprint
from go2kin_core.pipeline.ik_stage import ik_check_models, ik_run, ik_run_fingerprint
from go2kin_core.pipeline.runner import STAGES, Stage, _process_trial, _seed_run, new_run_id
from tests.pipeline import fakes

# --- the fake second stage ----------------------------------------------------------------------

FAKE = "fake"
FAKE_OUTPUT = "fake.txt"
FAKE_RECORD = "records/fake.json"


def fake_parameters(section):
    """Validator of the fake config section: one parameter, scale (default 1.0)."""
    unknown = sorted(set(section) - {"scale"})
    if unknown:
        raise ValueError(f"fake config: unknown keys {unknown}")
    scale = section.get("scale", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"fake config: scale must be a number, got {scale!r}")
    return {"scale": {"value": scale, "source": "user" if "scale" in section else "default"}}


def fake_input_hashes(output_dir, calibration, sync):
    hashes = {"pose2d": sha256_file(Path(output_dir) / "pose2d.h5")}
    for name, path in (("calibration", calibration), ("sync", sync)):
        if path is not None:
            assert Path(path) == Path(output_dir) / "inputs" / f"{name}.json"   # the frozen copy, never the original
            hashes[name] = sha256_file(path)
    return hashes


def fake_fingerprint(videos, output_dir, config, video_hashes, calibration=None, sync=None):
    """Covers the pose2d output's hash, the frozen input's hash and the scale parameter."""
    return fingerprint(input_hashes=fake_input_hashes(output_dir, calibration, sync),
                       parameters={"scale": fake_parameters(config)["scale"]["value"]}, fixed={},
                       spec_version="0.1", model_hashes={}, library_versions={})


def fake_run(videos, output_dir, config, device, workers, video_hashes, calibration=None, sync=None, fail=False):
    """Writes fake.txt and records/fake.json; with fail=True, a failed record, then raises."""
    output_dir = Path(output_dir)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    parameters = fake_parameters(config)
    hashes = fake_input_hashes(output_dir, calibration, sync)
    inputs = {name: {"file": "pose2d.h5" if name == "pose2d" else f"{name}.json", "sha256": value}
              for name, value in hashes.items()}
    value = fake_fingerprint(videos, output_dir, config, video_hashes, calibration, sync)

    def record(status, outputs, warnings):
        return RunRecord(stage=FAKE, spec_version="0.1", run_id=output_dir.name, status=status, started_at=started,
                         finished_at=started, duration_s=0.0, inputs=inputs, outputs=outputs, parameters=parameters,
                         fingerprint=value, warnings=warnings)

    try:
        if fail:
            raise RuntimeError("fake stage exploded")
        if calibration is not None:
            read_calibration(calibration)
        if sync is not None:
            read_sync(sync)
        (output_dir / FAKE_OUTPUT).write_text(f"scale {parameters['scale']['value']}; pose2d {hashes['pose2d']}")
        done = record("completed", {FAKE: {"file": FAKE_OUTPUT, "sha256": sha256_file(output_dir / FAKE_OUTPUT)}}, [])
    except Exception as exc:
        write_run_record(output_dir / FAKE_RECORD, record("failed", {}, [f"{type(exc).__name__}: {exc}"]))
        raise
    write_run_record(output_dir / FAKE_RECORD, done)
    return done


POSE2D = Stage(name="pose2d", output_file="pose2d.h5", record_file="records/pose2d.json", reads=(),
               fingerprint=functools.partial(_pose2d_run_fingerprint, resolve=fakes.fake_resolve),
               run=functools.partial(_pose2d_run, resolve=fakes.fake_resolve, build=fakes.fake_build))
IDS = Stage(name="ids", output_file="ids.h5", record_file="records/ids.json", reads=("calibration", "sync"),
            fingerprint=functools.partial(_ids_run_fingerprint, find_facts=fakes.fake_find_facts),
            run=functools.partial(_ids_run, find_facts=fakes.fake_find_facts))
POSE3D = Stage(name="pose3d", output_file="pose3d.h5", record_file="records/pose3d.json", reads=("calibration",),
               fingerprint=pose3d_run_fingerprint, run=pose3d_run)
POSE3D_FILT = Stage(name="pose3d_filt", output_file="pose3d_filt.h5", record_file="records/pose3d_filt.json",
                    reads=(), fingerprint=pose3d_filt_run_fingerprint, run=pose3d_filt_run)
FAKE_STAGE = Stage(name=FAKE, output_file=FAKE_OUTPUT, record_file=FAKE_RECORD, reads=("calibration",),
                   fingerprint=fake_fingerprint, run=fake_run)
FAILING_FAKE_STAGE = dataclasses.replace(FAKE_STAGE, run=functools.partial(fake_run, fail=True))
SYNC_FAKE_STAGE = dataclasses.replace(FAKE_STAGE, reads=("sync",))
TEST_STAGES = (POSE2D, FAKE_STAGE)


@pytest.fixture(autouse=True)
def fake_config_section(monkeypatch):
    monkeypatch.setitem(config_module.SECTION_VALIDATORS, FAKE, fake_parameters)


# --- trial inputs ---------------------------------------------------------------------------------

def make_calibration(path, cameras=("cam01",), translation=0.0):
    """Pinhole cameras; cam02 is turned 0.3 rad about y and moved 1 m, so two cameras' rays cross."""
    def camera(cam_id):
        turned = cam_id == "cam02"
        return Camera(size=(64, 48), model="pinhole", matrix=np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]]),
                      distortions=np.zeros(5), estimated_coefficients=[],
                      rotation=np.array([0.0, 0.3 if turned else 0.0, 0.0]),
                      translation=np.array([translation - (1.0 if turned else 0.0), 0.0, 0.0]))

    write_calibration(path, Calibration(cameras={c: camera(c) for c in cameras}, created_by="tests",
                                        created_at="2026-12-08T10:00:00+10:30"))
    return path


def make_sync(path, status="synced"):
    synced = status == "synced"
    write_sync(path, Sync(status=status, method="supplied", reference_camera="cam01" if synced else None,
                          offsets_s={"cam01": 0.0} if synced else None))
    return path


@dataclasses.dataclass
class Trial:
    videos: dict
    calibration: Path
    sync: Path
    run: Path
    tmp: Path


@pytest.fixture
def trial(tiny_video, tmp_path):
    videos = {"cam01": tiny_video(tmp_path / "trial" / "trial_cam01.mp4", n_frames=3)}
    return Trial(videos=videos, calibration=make_calibration(tmp_path / "trial" / "calibration.json"),
                 sync=make_sync(tmp_path / "trial" / "sync.json"), run=tmp_path / "run", tmp=tmp_path)


def call(trial, stages=TEST_STAGES, **arguments):
    """_process_trial on the trial with the test stages; keyword arguments override the defaults."""
    args = dict(videos=trial.videos, calibration=trial.calibration, sync=None, output_dir=trial.run, config=None,
                device="cpu", workers=1, video_hashes=None, force_from=None, stop_after=None)
    args.update(arguments)
    return _process_trial(**args, stages=stages)


def outcomes(result):
    return {name: (r["outcome"], r["reason"]) for name, r in result.items()}


def snapshot(folder):
    """Relative path -> (modification time in ns, SHA-256) of every file in the folder."""
    return {p.relative_to(folder).as_posix(): (p.stat().st_mtime_ns, sha256_file(p))
            for p in sorted(folder.rglob("*")) if p.is_file()}


# --- run ID and the stage list ------------------------------------------------------------------

def test_new_run_id_format():
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}", new_run_id())


def test_real_stage_list_is_pose2d_ids_pose3d_pose3d_filt_ik_and_matches_the_test_entries():
    # Five stages since session 9f (the ik stage added; before: the four up to pose3d_filt).
    assert [s.name for s in STAGES] == ["pose2d", "ids", "pose3d", "pose3d_filt", "ik"]
    real = STAGES[0]
    assert real.run is pose2d_run and real.fingerprint is pose2d_run_fingerprint and real.reads == ()
    assert (real.output_file, real.record_file) == (POSE2D.output_file, POSE2D.record_file)
    ids = STAGES[1]
    assert ids.run is ids_run and ids.fingerprint is ids_run_fingerprint and ids.reads == ("calibration", "sync")
    assert (ids.output_file, ids.record_file) == (IDS.output_file, IDS.record_file) == ("ids.h5", "records/ids.json")
    pose3d = STAGES[2]
    assert pose3d == POSE3D and pose3d.reads == ("calibration",)
    assert (pose3d.output_file, pose3d.record_file) == ("pose3d.h5", "records/pose3d.json")
    assert STAGES[3] == POSE3D_FILT and POSE3D_FILT.reads == ()
    ik = STAGES[4]
    assert ik.run is ik_run and ik.fingerprint is ik_run_fingerprint and ik.reads == ()
    assert ik.check_models is ik_check_models and ik.extra_folder == "ik_opensim"
    assert (ik.output_file, ik.record_file) == ("ik.h5", "records/ik.json")
    assert all(s.check_models is None and s.extra_folder is None for s in STAGES[:4])


# --- process_trial ----------------------------------------------------------------------------------

def test_first_call_runs_both_stages_and_lays_out_the_folder(trial, caplog):
    caplog.set_level("INFO", logger="go2kin_core.pipeline.runner")
    result = call(trial, sync=trial.sync)
    assert list(result) == ["pose2d", FAKE]
    assert outcomes(result) == {"pose2d": ("ran", "no output file"), FAKE: ("ran", "an earlier stage ran")}
    assert sorted(snapshot(trial.run)) == ["fake.txt", "inputs/calibration.json", "inputs/sync.json",
                                           "pose2d.h5", "records/fake.json", "records/pose2d.json"]
    assert (trial.run / "inputs" / "calibration.json").read_bytes() == trial.calibration.read_bytes()
    assert (trial.run / "inputs" / "sync.json").read_bytes() == trial.sync.read_bytes()
    for name, path in (("pose2d", "records/pose2d.json"), (FAKE, FAKE_RECORD)):
        record = read_run_record(trial.run / path)
        assert record == result[name]["record"] and record.status == "completed" and record.run_id == "run"
    assert [r.getMessage() for r in caplog.records if r.name == "go2kin_core.pipeline.runner"] == [
        "pose2d: starting (no output file)", "pose2d: ran (no output file)",
        "fake: starting (an earlier stage ran)", "fake: ran (an earlier stage ran)"]


def test_second_identical_call_skips_both_and_rewrites_nothing(trial):
    call(trial)
    before = snapshot(trial.run)
    result = call(trial)
    assert outcomes(result) == {"pose2d": ("skipped", None), FAKE: ("skipped", None)}
    assert result["pose2d"]["record"] == read_run_record(trial.run / "records" / "pose2d.json")
    assert snapshot(trial.run) == before


def test_change_to_the_second_stage_parameter_reruns_only_it(trial):
    call(trial)
    pose2d_before = snapshot(trial.run)["pose2d.h5"]
    result = call(trial, config={FAKE: {"scale": 2.0}})
    assert outcomes(result) == {"pose2d": ("skipped", None), FAKE: ("ran", "fingerprint differs")}
    assert result[FAKE]["record"].parameters["scale"] == {"value": 2.0, "source": "user"}
    assert snapshot(trial.run)["pose2d.h5"] == pose2d_before


def test_change_to_detection_interval_reruns_both(trial):
    call(trial)
    result = call(trial, config={"pose2d": {"detection_interval": 2}})
    assert outcomes(result) == {"pose2d": ("ran", "fingerprint differs"), FAKE: ("ran", "an earlier stage ran")}
    assert result["pose2d"]["record"].parameters["detection_interval"] == {"value": 2, "source": "user"}


@pytest.mark.parametrize("force_from, expected", [
    ("pose2d", {"pose2d": ("ran", "forced"), FAKE: ("ran", "an earlier stage ran")}),
    (FAKE, {"pose2d": ("skipped", None), FAKE: ("ran", "forced")}),
])
def test_force_from(trial, force_from, expected):
    call(trial)
    assert outcomes(call(trial, force_from=force_from)) == expected


def test_failing_second_stage_writes_failed_record_and_resumes(trial):
    with pytest.raises(RuntimeError, match="fake stage exploded"):
        call(trial, stages=(POSE2D, FAILING_FAKE_STAGE))
    record = read_run_record(trial.run / FAKE_RECORD)
    assert record.status == "failed" and not (trial.run / FAKE_OUTPUT).exists()
    assert read_run_record(trial.run / "records" / "pose2d.json").status == "completed"
    result = call(trial)                                        # fault removed
    assert outcomes(result) == {"pose2d": ("skipped", None), FAKE: ("ran", "no output file")}
    assert read_run_record(trial.run / FAKE_RECORD).status == "completed"


def test_record_not_completed_is_rerun(trial):
    call(trial)
    record = read_run_record(trial.run / FAKE_RECORD)
    write_run_record(trial.run / FAKE_RECORD, dataclasses.replace(record, status="failed"))
    assert outcomes(call(trial))[FAKE] == ("ran", "record missing or not completed")


@pytest.mark.parametrize("altered, expected", [
    ("pose2d.h5", {"pose2d": ("ran", "output file changed since its record"), FAKE: ("ran", "an earlier stage ran")}),
    (FAKE_OUTPUT, {"pose2d": ("skipped", None), FAKE: ("ran", "output file changed since its record")}),
])
def test_output_file_altered_on_disk(trial, altered, expected):
    call(trial)
    with open(trial.run / altered, "ab") as f:
        f.write(b"altered")
    assert outcomes(call(trial)) == expected


def test_stop_after_pose2d_needs_no_calibration_then_the_rest_runs(trial):
    result = call(trial, calibration=None, stop_after="pose2d")
    assert outcomes(result) == {"pose2d": ("ran", "no output file"), FAKE: ("not run", None)}
    assert result[FAKE]["record"] is None
    assert not (trial.run / "inputs").exists() and not (trial.run / FAKE_OUTPUT).exists()

    result = call(trial)                                        # same folder, calibration now given
    assert outcomes(result) == {"pose2d": ("skipped", None), FAKE: ("ran", "no output file")}
    assert (trial.run / "inputs" / "calibration.json").read_bytes() == trial.calibration.read_bytes()


def test_stages_after_stop_after_keep_their_record_when_nothing_reruns(trial):
    call(trial)
    result = call(trial, stop_after="pose2d")
    assert outcomes(result) == {"pose2d": ("skipped", None), FAKE: ("not run", None)}
    assert result[FAKE]["record"].status == "completed"


def test_rerun_removes_files_of_stages_after_stop_after(trial):
    call(trial)
    result = call(trial, stop_after="pose2d", force_from="pose2d")
    assert outcomes(result) == {"pose2d": ("ran", "forced"), FAKE: ("not run", None)}
    assert not (trial.run / FAKE_OUTPUT).exists() and not (trial.run / FAKE_RECORD).exists()


def test_full_run_without_calibration_is_refused_before_anything_is_written(trial):
    with pytest.raises(ValueError, match=r"stage fake reads calibration\.json, but calibration is None"):
        call(trial, calibration=None)
    assert not trial.run.exists()


def test_camera_missing_from_calibration(trial):
    only_cam02 = make_calibration(trial.tmp / "trial" / "calibration_cam02.json", cameras=("cam02",))
    with pytest.raises(ValueError, match=r"cameras \['cam01'\] are not in calibration\.json"):
        call(trial, calibration=only_cam02)
    assert not trial.run.exists()
    result = call(trial, calibration=only_cam02, stop_after="pose2d")
    assert outcomes(result)["pose2d"] == ("ran", "no output file")
    assert (trial.run / "inputs" / "calibration.json").read_bytes() == only_cam02.read_bytes()


def test_frozen_calibration_cannot_change(trial):
    call(trial)
    frozen_before = (trial.run / "inputs" / "calibration.json").read_bytes()
    other = make_calibration(trial.tmp / "trial" / "calibration_new.json", translation=1.0)
    with pytest.raises(ValueError, match="differs from this run's frozen calibration.json"):
        call(trial, calibration=other)
    assert (trial.run / "inputs" / "calibration.json").read_bytes() == frozen_before
    assert outcomes(call(trial)) == {"pose2d": ("skipped", None), FAKE: ("skipped", None)}   # same file
    copy = trial.tmp / "elsewhere" / "calibration.json"                                    # same bytes
    copy.parent.mkdir()
    copy.write_bytes(trial.calibration.read_bytes())
    assert outcomes(call(trial, calibration=copy)) == {"pose2d": ("skipped", None), FAKE: ("skipped", None)}


def test_config_error_is_raised_before_inputs_is_created(trial):
    trial.run.mkdir()
    with pytest.raises(ValueError, match="detection_interval"):
        call(trial, config={"pose2d": {"detection_interval": 0}})
    assert list(trial.run.iterdir()) == []


@pytest.mark.parametrize("arguments, match", [
    ({"stop_after": "pose3d"}, r"stop_after 'pose3d' is not a stage \(stages: \['pose2d', 'fake'\]\)"),
    ({"force_from": "pose3d"}, r"force_from 'pose3d' is not a stage \(stages: \['pose2d', 'fake'\]\)"),
    ({"force_from": FAKE, "stop_after": "pose2d"}, r"force_from 'fake' comes after stop_after 'pose2d'"),
])
def test_bad_stage_names_are_refused(trial, arguments, match):
    with pytest.raises(ValueError, match=match):
        call(trial, **arguments)
    assert not trial.run.exists()


def test_given_video_hashes_are_used_and_videos_not_hashed(trial, monkeypatch):
    video_paths = {Path(p) for p in trial.videos.values()}
    hashed = []

    def guarded_sha256(path):
        hashed.append(Path(path))
        assert Path(path) not in video_paths, f"video {path} was hashed"
        return sha256_file(path)

    monkeypatch.setattr(runner, "sha256_file", guarded_sha256)
    monkeypatch.setattr(pose2d_stage, "sha256_file", guarded_sha256)
    result = call(trial, video_hashes={"cam01": "f" * 64})
    assert result["pose2d"]["record"].inputs["videos"]["cam01"]["sha256"] == "f" * 64
    assert outcomes(call(trial, video_hashes={"cam01": "f" * 64}))["pose2d"] == ("skipped", None)
    assert hashed                                                   # the guard was in place


def test_video_hashes_computed_once_per_call(trial, monkeypatch):
    call(trial)
    video = Path(trial.videos["cam01"])
    counts = []

    def counting_sha256(path):
        counts.append(Path(path))
        return sha256_file(path)

    monkeypatch.setattr(runner, "sha256_file", counting_sha256)
    monkeypatch.setattr(pose2d_stage, "sha256_file", counting_sha256)
    assert outcomes(call(trial, config={"pose2d": {"detection_interval": 2}}))["pose2d"][0] == "ran"
    assert counts.count(video) == 1


def test_sync_with_no_offsets_is_refused_when_a_stage_in_scope_reads_it(trial):
    unsynced = make_sync(trial.tmp / "trial" / "sync_none.json", status="none")
    with pytest.raises(ValueError, match="sync.json has status 'none' and holds no offsets; stage fake needs them"):
        call(trial, stages=(POSE2D, SYNC_FAKE_STAGE), sync=unsynced)
    assert not trial.run.exists()


def test_sync_with_no_offsets_is_accepted_when_no_stage_in_scope_reads_it(trial):
    unsynced = make_sync(trial.tmp / "trial" / "sync_none.json", status="none")
    result = call(trial, stages=(POSE2D, SYNC_FAKE_STAGE), sync=unsynced, stop_after="pose2d")
    assert outcomes(result) == {"pose2d": ("ran", "no output file"), FAKE: ("not run", None)}
    assert (trial.run / "inputs" / "sync.json").read_bytes() == unsynced.read_bytes()


def test_stage_reading_sync_gets_the_frozen_copy(trial):
    result = call(trial, stages=(POSE2D, SYNC_FAKE_STAGE), calibration=None, sync=trial.sync)
    assert outcomes(result)[FAKE] == ("ran", "an earlier stage ran")
    assert set(result[FAKE]["record"].inputs) == {"pose2d", "sync"}
    assert not (trial.run / "inputs" / "calibration.json").exists()


def test_pose2d_through_process_trial_equals_a_direct_run(trial):
    config = {"pose2d": {"detection_interval": 2}}
    direct = _pose2d_run(trial.videos, trial.tmp / "direct", config["pose2d"], "cpu", 1, None,
                         resolve=fakes.fake_resolve, build=fakes.fake_build)
    via = call(trial, config=config)["pose2d"]["record"]
    assert via.fingerprint == direct.fingerprint
    assert via.parameters == direct.parameters and via.fixed == direct.fixed
    a, b = read_pose2d(trial.tmp / "direct" / "pose2d.h5"), read_pose2d(trial.run / "pose2d.h5")
    assert a.keypoint_names == b.keypoint_names and list(a.cameras) == list(b.cameras)
    for name in ("n_detections", "keypoints", "keypoint_scores", "bboxes", "bbox_scores", "bbox_source"):
        np.testing.assert_array_equal(getattr(a.cameras["cam01"], name), getattr(b.cameras["cam01"], name))


# --- seed_run ---------------------------------------------------------------------------------------

def seed(trial, name="seeded"):
    """Seed a new run folder from trial.run; returns (its path, the stages copied)."""
    new_run = trial.tmp / name
    return new_run, _seed_run(new_run, trial.run, stages=TEST_STAGES)


def test_seed_then_same_inputs_skips_every_stage(trial):
    call(trial)
    new_run, copied = seed(trial)
    assert copied == ["pose2d", FAKE]
    assert sorted(snapshot(new_run)) == ["fake.txt", "pose2d.h5", "records/fake.json", "records/pose2d.json"]
    for name in ("pose2d.h5", "fake.txt", "records/pose2d.json", "records/fake.json"):
        assert (new_run / name).read_bytes() == (trial.run / name).read_bytes()
    assert read_run_record(new_run / "records" / "pose2d.json").run_id == "run"    # the run that computed it
    result = call(trial, output_dir=new_run)
    assert outcomes(result) == {"pose2d": ("skipped", None), FAKE: ("skipped", None)}
    assert (new_run / "inputs" / "calibration.json").read_bytes() == trial.calibration.read_bytes()


def test_seed_then_recalibration_reruns_only_the_stage_reading_the_calibration(trial):
    call(trial)
    old_frozen = (trial.run / "inputs" / "calibration.json").read_bytes()
    new_run, _ = seed(trial)
    recalibrated = make_calibration(trial.tmp / "trial" / "calibration_new.json", translation=1.0)
    result = call(trial, output_dir=new_run, calibration=recalibrated)
    assert outcomes(result) == {"pose2d": ("skipped", None), FAKE: ("ran", "fingerprint differs")}
    assert result["pose2d"]["record"].run_id == "run" and result[FAKE]["record"].run_id == "seeded"
    assert (new_run / "inputs" / "calibration.json").read_bytes() == recalibrated.read_bytes()
    assert (trial.run / "inputs" / "calibration.json").read_bytes() == old_frozen


def test_seeded_run_survives_deleting_the_run_it_came_from(trial):
    import shutil

    call(trial)
    new_run, _ = seed(trial)
    call(trial, output_dir=new_run)
    shutil.rmtree(trial.run)
    assert outcomes(call(trial, output_dir=new_run)) == {"pose2d": ("skipped", None), FAKE: ("skipped", None)}
    assert outcomes(call(trial, output_dir=new_run, config={FAKE: {"scale": 3.0}}))[FAKE] == ("ran", "fingerprint differs")


@pytest.mark.parametrize("damage", ["pose2d failed", "pose2d altered", "fake failed", "fake altered"])
def test_seed_stops_at_a_failed_or_altered_stage(trial, damage):
    call(trial)
    stage = POSE2D if damage.startswith("pose2d") else FAKE_STAGE
    if damage.endswith("failed"):
        record = read_run_record(trial.run / stage.record_file)
        write_run_record(trial.run / stage.record_file, dataclasses.replace(record, status="failed"))
    else:
        with open(trial.run / stage.output_file, "ab") as f:
            f.write(b"altered")
    new_run, copied = seed(trial)
    expected = [] if stage is POSE2D else ["pose2d"]
    assert copied == expected
    assert sorted(snapshot(new_run)) == sorted(n for s in TEST_STAGES if s.name in expected
                                               for n in (s.output_file, s.record_file))


def test_seed_refuses_a_non_empty_new_run(trial):
    call(trial)
    new_run = trial.tmp / "seeded"
    new_run.mkdir()
    (new_run / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="exists and is not an empty folder"):
        _seed_run(new_run, trial.run, stages=TEST_STAGES)
    assert [p.name for p in new_run.iterdir()] == ["notes.txt"]


# --- the three real stages: pose2d (fake models), ids, pose3d -----------------------------------------

REAL_STAGES = (POSE2D, IDS, POSE3D)


@pytest.fixture
def two_cameras(tiny_video, tmp_path):
    """A trial seen by two cameras: the ids stage needs at least two."""
    videos = {cam_id: tiny_video(tmp_path / "trial" / f"trial_{cam_id}.mp4", n_frames=3) for cam_id in ("cam01", "cam02")}
    calibration = make_calibration(tmp_path / "trial" / "calibration.json", cameras=("cam01", "cam02"))
    sync = tmp_path / "trial" / "sync.json"
    write_sync(sync, Sync(status="synced", method="supplied", reference_camera="cam01",
                          offsets_s={"cam01": 0.0, "cam02": 0.0}))
    return Trial(videos=videos, calibration=calibration, sync=sync, run=tmp_path / "run", tmp=tmp_path)


def call_real(trial, **arguments):
    return call(trial, stages=REAL_STAGES, **dict(dict(sync=trial.sync), **arguments))


def test_real_stages_first_call_runs_all_then_a_second_skips_all(two_cameras):
    result = call_real(two_cameras)
    assert outcomes(result) == {"pose2d": ("ran", "no output file"), "ids": ("ran", "an earlier stage ran"),
                                "pose3d": ("ran", "an earlier stage ran")}
    assert sorted(snapshot(two_cameras.run)) == ["ids.h5", "inputs/calibration.json", "inputs/sync.json",
                                                 "pose2d.h5", "pose3d.h5", "records/ids.json", "records/pose2d.json",
                                                 "records/pose3d.json"]
    for stage in ("ids", "pose3d"):
        record = read_run_record(two_cameras.run / "records" / f"{stage}.json")
        assert record == result[stage]["record"] and record.status == "completed"
        assert record.inputs["calibration"]["sha256"] == sha256_file(two_cameras.calibration)
    before = snapshot(two_cameras.run)
    assert outcomes(call_real(two_cameras)) == {"pose2d": ("skipped", None), "ids": ("skipped", None),
                                                "pose3d": ("skipped", None)}
    assert snapshot(two_cameras.run) == before


def test_real_stages_changed_ids_parameter_reruns_ids_and_pose3d(two_cameras):
    call_real(two_cameras)
    pose2d_before = snapshot(two_cameras.run)["pose2d.h5"]
    result = call_real(two_cameras, config={"ids": {"track_memory_s": 2.0}})
    assert outcomes(result) == {"pose2d": ("skipped", None), "ids": ("ran", "fingerprint differs"),
                                "pose3d": ("ran", "an earlier stage ran")}
    assert result["ids"]["record"].parameters["track_memory_s"] == {"value": 2.0, "source": "user"}
    assert snapshot(two_cameras.run)["pose2d.h5"] == pose2d_before


def test_real_stages_changed_pose3d_parameter_reruns_pose3d_only(two_cameras):
    call_real(two_cameras)
    before = snapshot(two_cameras.run)
    result = call_real(two_cameras, config={"pose3d": {"min_cameras_to_solve": 2}})
    assert outcomes(result) == {"pose2d": ("skipped", None), "ids": ("skipped", None),
                                "pose3d": ("ran", "fingerprint differs")}
    assert result["pose3d"]["record"].parameters["min_cameras_to_solve"] == {"value": 2, "source": "user"}
    after = snapshot(two_cameras.run)
    for name in ("pose2d.h5", "ids.h5", "records/pose2d.json", "records/ids.json"):
        assert after[name] == before[name]


def test_real_stages_stop_after_pose2d_without_calibration_then_ids_and_pose3d_run(two_cameras):
    result = call_real(two_cameras, calibration=None, sync=None, stop_after="pose2d")
    assert outcomes(result) == {"pose2d": ("ran", "no output file"), "ids": ("not run", None),
                                "pose3d": ("not run", None)}
    assert not (two_cameras.run / "inputs").exists()
    result = call_real(two_cameras)
    assert outcomes(result) == {"pose2d": ("skipped", None), "ids": ("ran", "no output file"),
                                "pose3d": ("ran", "an earlier stage ran")}


def test_real_stages_seed_then_recalibration_skips_pose2d_and_runs_ids_and_pose3d(two_cameras):
    call_real(two_cameras)
    new_run = two_cameras.tmp / "seeded"
    assert _seed_run(new_run, two_cameras.run, stages=REAL_STAGES) == ["pose2d", "ids", "pose3d"]
    recalibrated = make_calibration(two_cameras.tmp / "trial" / "calibration_new.json", cameras=("cam01", "cam02"),
                                    translation=1.0)
    result = call_real(two_cameras, output_dir=new_run, calibration=recalibrated)
    assert outcomes(result) == {"pose2d": ("skipped", None), "ids": ("ran", "fingerprint differs"),
                                "pose3d": ("ran", "an earlier stage ran")}
    assert result["pose2d"]["record"].run_id == "run" and result["ids"]["record"].run_id == "seeded"


# --- the four real stages: pose3d_filt after the three ----------------------------------------------

FOUR_STAGES = REAL_STAGES + (POSE3D_FILT,)


def test_four_stages_first_call_runs_all_then_a_second_skips_all(two_cameras):
    result = call(two_cameras, stages=FOUR_STAGES, sync=two_cameras.sync)
    assert outcomes(result) == {"pose2d": ("ran", "no output file"), "ids": ("ran", "an earlier stage ran"),
                                "pose3d": ("ran", "an earlier stage ran"),
                                "pose3d_filt": ("ran", "an earlier stage ran")}
    record = read_run_record(two_cameras.run / "records" / "pose3d_filt.json")
    assert record == result["pose3d_filt"]["record"] and record.status == "completed"
    assert record.inputs == {"pose3d": {"file": "pose3d.h5", "sha256": sha256_file(two_cameras.run / "pose3d.h5")}}
    before = snapshot(two_cameras.run)
    assert outcomes(call(two_cameras, stages=FOUR_STAGES, sync=two_cameras.sync)) == {
        "pose2d": ("skipped", None), "ids": ("skipped", None), "pose3d": ("skipped", None),
        "pose3d_filt": ("skipped", None)}
    assert snapshot(two_cameras.run) == before


def test_four_stages_changed_pose3d_filt_parameter_reruns_pose3d_filt_only(two_cameras):
    call(two_cameras, stages=FOUR_STAGES, sync=two_cameras.sync)
    before = snapshot(two_cameras.run)
    result = call(two_cameras, stages=FOUR_STAGES, sync=two_cameras.sync, config={"pose3d_filt": {"cutoff_hz": 6.0}})
    assert outcomes(result) == {"pose2d": ("skipped", None), "ids": ("skipped", None), "pose3d": ("skipped", None),
                                "pose3d_filt": ("ran", "fingerprint differs")}
    assert result["pose3d_filt"]["record"].parameters["cutoff_hz"] == {"value": 6.0, "source": "user"}
    after = snapshot(two_cameras.run)
    for name in ("pose2d.h5", "ids.h5", "pose3d.h5", "records/pose2d.json", "records/ids.json", "records/pose3d.json"):
        assert after[name] == before[name]
    assert after["pose3d_filt.h5"] != before["pose3d_filt.h5"]


def test_four_stages_changed_min_cameras_to_keep_reruns_pose3d_filt_only(two_cameras):
    call(two_cameras, stages=FOUR_STAGES, sync=two_cameras.sync)
    before = snapshot(two_cameras.run)
    result = call(two_cameras, stages=FOUR_STAGES, sync=two_cameras.sync,
                  config={"pose3d_filt": {"min_cameras_to_keep": 4}})
    assert outcomes(result) == {"pose2d": ("skipped", None), "ids": ("skipped", None), "pose3d": ("skipped", None),
                                "pose3d_filt": ("ran", "fingerprint differs")}
    record = result["pose3d_filt"]["record"]
    assert record.parameters["min_cameras_to_keep"] == {"value": 4, "source": "user"}
    assert (record.qa["n_cameras"], record.qa["min_cameras_to_keep_applied"]) == (2, 2)   # 2 cameras: nothing masked
    assert all(person["samples"]["masked_below_min_cameras"] == 0 for person in record.qa["persons"])
    after = snapshot(two_cameras.run)
    for name in ("pose2d.h5", "ids.h5", "pose3d.h5", "records/pose2d.json", "records/ids.json", "records/pose3d.json"):
        assert after[name] == before[name]
    assert after["records/pose3d_filt.json"] != before["records/pose3d_filt.json"]
