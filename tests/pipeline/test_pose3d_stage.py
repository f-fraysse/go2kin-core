"""The pose3d stage on a synthetic run folder with known answers (scene: tests/pipeline/synthetic_run.py).

pose2d.h5 is the ids tests' scene; ids.h5 is written directly with that scene's known answer (the
ids tests check that the ids stage finds it), so these tests do not depend on the ids method.
C = 4 cameras and K = 14 keypoints, so a swapped camera and keypoint axis cannot pass.
Common frames 0 to 2: cam01, cam02, cam04 see both people (cam03 has no frame); frames 3 to 19:
all four cameras; frame 20: only cam03 has a frame, so no person is seen.
"""

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest

from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ids_formats import Ids, write_ids
from go2kin_core.formats.pose3d_formats import read_pose3d
from go2kin_core.formats.run_record import read_run_record
from go2kin_core.pipeline import pose3d_stage
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.pose3d_stage import (
    fixed_values,
    pose3d_fingerprint,
    pose3d_parameters,
    pose3d_run,
    pose3d_run_fingerprint,
)
from tests.methods.synthetic_scene import K_KEYPOINTS
from tests.pipeline.synthetic_run import (
    CAMERAS,
    F_COMMON,
    FPS,
    N_FRAMES,
    NAMES,
    SHIFTS,
    SLOTS,
    make_calibration,
    make_pose2d,
    people_at,
    write_pose2d_and_record,
)

C, K = len(CAMERAS), K_KEYPOINTS
OFF_PX = 300.0          # a camera this far off (pixels) is far outside any passing set at 0.1 m


def camera_frame():
    """(F, C) frame of each camera at each common frame, -1 outside its video."""
    return np.array([[f + SHIFTS[c] if 0 <= f + SHIFTS[c] < N_FRAMES[c] else -1 for c in CAMERAS]
                     for f in range(F_COMMON)], dtype=np.int32)


def make_ids(persons=True):
    """The scene's ids.h5 content: person 0 is A, person 1 is B; cam01 slot 2 is A's duplicate."""
    frames = camera_frame()
    ids = np.full((F_COMMON, 2, C), -1, dtype=np.int32)
    for c, cam_id in enumerate(CAMERAS):
        for p in range(2):
            ids[:, p, c] = np.where(frames[:, c] >= 0, SLOTS[cam_id][p], -1)
    ids[(frames >= 0).sum(axis=1) < 2] = -1                              # one camera only: no person
    if not persons:
        ids = ids[:, :0]
    duplicate_of = np.full((F_COMMON, C, 3), -1, dtype=np.int32)
    duplicate_of[frames[:, 0] >= 0, 0, 2] = SLOTS["cam01"][0]
    seen = np.any(ids >= 0, axis=2)
    return Ids(cameras=list(CAMERAS), fps=FPS, camera_frame=frames, ids=ids, duplicate_of=duplicate_of,
               n_pairs=seen.astype(np.int32), pair_cost=np.where(seen, 0.0, np.nan).astype(np.float32))


def set_keypoint(pose2d, cam_id, common_frame, person, keypoint, shift_px=None, score=None):
    """Move (x + shift_px) or rescore one keypoint of one person in one camera, in place."""
    cam = pose2d.cameras[cam_id]
    g, d = common_frame + SHIFTS[cam_id], SLOTS[cam_id][person]
    if shift_px is not None:
        cam.keypoints[g, d, keypoint, 0] += np.float32(shift_px)
    if score is not None:
        cam.keypoint_scores[g, d, keypoint] = score


@dataclasses.dataclass
class Run:
    folder: Path
    calibration: Path


def write_run(folder, pose2d=None, ids=None):
    write_pose2d_and_record(folder, make_pose2d() if pose2d is None else pose2d)
    write_ids(folder / "ids.h5", make_ids() if ids is None else ids)


@pytest.fixture
def run(tmp_path):
    """A run folder after ids: pose2d.h5, records/pose2d.json, ids.h5 and inputs/calibration.json."""
    folder = tmp_path / "run"
    write_run(folder)
    (folder / "inputs").mkdir()
    return Run(folder=folder, calibration=make_calibration(folder / "inputs" / "calibration.json"))


def run_pose3d(run, config=None):
    return pose3d_run({}, run.folder, config, "cpu", None, None, run.calibration)


def fingerprint_of(run, config=None):
    return pose3d_run_fingerprint({}, run.folder, config, None, run.calibration)


def assert_qa_adds_up(qa):
    points = qa["points"]
    assert (points["solved"] + points["missing_fewer_than_2_available"] + points["missing_no_set_passed"]
            == points["person_seen"])
    assert sum(qa["solved_by_cameras_used"].values()) == points["solved"]


# --- config ---------------------------------------------------------------------------------------

def test_pose3d_parameters_defaults_and_user_values():
    p = pose3d_parameters({"min_cameras_to_solve": 2})
    assert p["min_cameras_to_solve"] == {"value": 2, "source": "user"}
    assert p["residual_threshold_m"] == {"value": 0.100, "source": "default"}
    assert set(p) == set(DEFAULTS["pose3d"]) == {"residual_threshold_m", "min_cameras_to_solve"}
    assert pose3d_parameters(None) == pose3d_parameters({})
    assert pose3d_parameters({"residual_threshold_m": 1000})["residual_threshold_m"]["value"] == 1000  # never drop
    assert FIXED["pose3d"]["keypoint_score"]["value"] == 0.3


@pytest.mark.parametrize("config, match", [
    ({"keypoint_score": 0.5}, "unknown keys"),
    ({"residual_threshold_m": 0}, "residual_threshold_m"),
    ({"residual_threshold_m": -0.1}, "residual_threshold_m"),
    ({"residual_threshold_m": float("nan")}, "residual_threshold_m"),
    ({"residual_threshold_m": float("inf")}, "residual_threshold_m"),
    ({"residual_threshold_m": True}, "residual_threshold_m"),
    ({"residual_threshold_m": "0.1"}, "residual_threshold_m"),
    ({"min_cameras_to_solve": 1}, "min_cameras_to_solve"),
    ({"min_cameras_to_solve": 2.0}, "min_cameras_to_solve"),
    ({"min_cameras_to_solve": True}, "min_cameras_to_solve"),
    ({"min_cameras_to_solve": "3"}, "min_cameras_to_solve"),
])
def test_pose3d_parameters_rejected(config, match):
    with pytest.raises(ValueError, match=match):
        pose3d_parameters(config)


# --- the stage on the synthetic scene -------------------------------------------------------------

def test_clean_scene_solves_every_point_from_every_camera_at_the_true_positions(run):
    record = run_pose3d(run)
    assert record.status == "completed" and record.stage == "pose3d" and record.run_id == "run"
    pose3d = read_pose3d(run.folder / "pose3d.h5")                     # passes the format's validation
    assert pose3d.cameras == CAMERAS and pose3d.keypoint_names == NAMES and pose3d.fps == FPS
    assert pose3d.points.shape == (F_COMMON, 2, K, 3) and pose3d.score.shape == (F_COMMON, 2, K)
    assert pose3d.camera_state.shape == pose3d.residual.shape == (F_COMMON, 2, C, K)

    truth = np.stack([people_at(f) for f in range(F_COMMON - 1)])      # (20, 2, K, 3)
    np.testing.assert_allclose(pose3d.points[:-1], truth, atol=1e-4)
    has_frame = (camera_frame()[:-1] >= 0)                              # (20, C)
    expected_state = np.where(has_frame[:, None, :, None], 2, 0) * np.ones((1, 2, 1, K), dtype=np.uint8)
    np.testing.assert_array_equal(pose3d.camera_state[:-1], expected_state)
    assert np.nanmax(pose3d.residual) < 1e-4
    np.testing.assert_allclose(pose3d.score[:-1], 0.9, rtol=1e-6)

    # Frame 20: the person is not seen (only cam03 has a frame): state 0 and NaN everywhere.
    assert np.all(pose3d.camera_state[-1] == 0)
    assert np.all(np.isnan(pose3d.points[-1])) and np.all(np.isnan(pose3d.score[-1]))
    assert np.all(np.isnan(pose3d.residual[-1]))

    qa = record.qa
    assert (qa["n_frames"], qa["fps"], qa["n_persons"], qa["n_keypoints"]) == (F_COMMON, FPS, 2, K)
    assert qa["points"] == {"person_seen": 20 * 2 * K, "solved": 20 * 2 * K, "missing_fewer_than_2_available": 0,
                            "missing_no_set_passed": 0}
    assert qa["solved_by_cameras_used"] == {"2": 0, "3": 3 * 2 * K, "4": 17 * 2 * K}
    assert qa["solved_from_fewer_than_available"] == 0
    assert qa["cameras_left_out"] == {cam: 0 for cam in CAMERAS}
    assert qa["residual_m"]["median"] < 1e-4 and qa["residual_left_out_m"] == {"median": None, "p95": None}
    assert qa["points_not_undistorted"] == 0 and record.warnings == []
    assert_qa_adds_up(qa)

    assert set(record.inputs) == {"pose2d", "ids", "calibration"}
    assert record.inputs["ids"] == {"file": "ids.h5", "sha256": sha256_file(run.folder / "ids.h5")}
    assert record.inputs["calibration"] == {"file": "calibration.json", "sha256": sha256_file(run.calibration)}
    assert record.outputs == {"pose3d": {"file": "pose3d.h5", "sha256": sha256_file(run.folder / "pose3d.h5")}}
    assert record.models == {} and record.execution == {}
    assert record.parameters == {"residual_threshold_m": {"value": 0.1, "source": "default"},
                                 "min_cameras_to_solve": {"value": 3, "source": "default"}}
    assert record.fixed == {
        "keypoint_score": {"value": 0.3, "source": "Pose2Sim's default (likelihood_threshold_triangulation), the "
                                                   "value Go2Kin v1 ran, and the value of sessions 5c and 5d"},
        "undistort_max_iterations": {"value": 100,
                                     "source": "methods/camera.py UNDISTORT_MAX_ITERATIONS (session 4a; docs/parameters.md)"},
        "undistort_tolerance_px": {"value": 1e-12,
                                   "source": "methods/camera.py UNDISTORT_TOLERANCE_PX (session 4a; docs/parameters.md)"},
        "round_trip_tolerance_px": {"value": 0.01,
                                    "source": "methods/camera.py ROUND_TRIP_TOLERANCE_PX (session 4a; docs/parameters.md)"},
    }
    assert set(record.software) == {"go2kin_core", "git_commit", "git_dirty", "python", "numpy", "h5py", "opencv"}
    assert read_run_record(run.folder / "records" / "pose3d.json") == record


def test_keypoint_under_the_score_gate_leaves_its_camera_out(run):
    pose2d = make_pose2d()
    set_keypoint(pose2d, "cam02", 10, 0, 5, score=0.2)                 # under 0.3: not available
    set_keypoint(pose2d, "cam02", 10, 0, 6, score=0.3)                 # at the gate: available
    write_run(run.folder, pose2d)
    record = run_pose3d(run)
    pose3d = read_pose3d(run.folder / "pose3d.h5")
    np.testing.assert_array_equal(pose3d.camera_state[10, 0, :, 5], [2, 0, 2, 2])
    assert np.isnan(pose3d.residual[10, 0, 1, 5])
    np.testing.assert_array_equal(pose3d.camera_state[10, 0, :, 6], [2, 2, 2, 2])
    np.testing.assert_allclose(pose3d.points[10, 0, 5], people_at(10)[0, 5], atol=1e-4)
    assert record.qa["solved_by_cameras_used"]["3"] == 3 * 2 * K + 1
    assert record.qa["solved_from_fewer_than_available"] == 0          # cam02 was not available
    assert_qa_adds_up(record.qa)


def test_one_wrong_camera_is_left_out_with_its_residual_stored(run):
    pose2d = make_pose2d()
    set_keypoint(pose2d, "cam04", 8, 1, 7, shift_px=OFF_PX)            # cam04, person B, keypoint 7, frame 8
    write_run(run.folder, pose2d)
    record = run_pose3d(run)
    pose3d = read_pose3d(run.folder / "pose3d.h5")
    # Indexed (frame, person, camera, keypoint): a swapped camera and keypoint axis would not find it.
    np.testing.assert_array_equal(pose3d.camera_state[8, 1, :, 7], [2, 2, 2, 1])
    assert pose3d.residual[8, 1, 3, 7] > 0.5 and np.all(pose3d.residual[8, 1, :3, 7] < 1e-4)
    np.testing.assert_allclose(pose3d.points[8, 1, 7], people_at(8)[1, 7], atol=1e-4)
    assert np.sum(pose3d.camera_state == 1) == 1
    qa = record.qa
    assert qa["solved_from_fewer_than_available"] == 1
    assert qa["cameras_left_out"] == {"cam01": 0, "cam02": 0, "cam03": 0, "cam04": 1}
    assert qa["residual_left_out_m"]["median"] == pytest.approx(float(pose3d.residual[8, 1, 3, 7]))
    assert_qa_adds_up(qa)


@pytest.mark.parametrize("min_cameras_to_solve, solved", [(3, False), (2, True)])
def test_min_cameras_to_solve_from_the_config_is_honoured(run, min_cameras_to_solve, solved):
    pose2d = make_pose2d()
    set_keypoint(pose2d, "cam01", 1, 0, 4, shift_px=OFF_PX)            # frame 1: 3 cameras available, one wrong
    write_run(run.folder, pose2d)
    record = run_pose3d(run, {"min_cameras_to_solve": min_cameras_to_solve})
    assert record.parameters["min_cameras_to_solve"] == {"value": min_cameras_to_solve, "source": "user"}
    pose3d = read_pose3d(run.folder / "pose3d.h5")
    state = pose3d.camera_state[1, 0, :, 4]
    if solved:
        np.testing.assert_array_equal(state, [1, 2, 0, 2])                 # the pair without cam01
        np.testing.assert_allclose(pose3d.points[1, 0, 4], people_at(1)[0, 4], atol=1e-4)
        assert record.qa["points"]["missing_no_set_passed"] == 0
    else:
        np.testing.assert_array_equal(state, [1, 1, 0, 1])                 # available, none used
        assert np.all(np.isnan(pose3d.points[1, 0, 4])) and np.all(np.isnan(pose3d.residual[1, 0, :, 4]))
        assert record.qa["points"]["missing_no_set_passed"] == 1
    assert_qa_adds_up(record.qa)


def test_score_is_the_mean_of_the_used_cameras_scores(run):
    pose2d = make_pose2d()
    camera_scores = {"cam01": 0.6, "cam02": 0.7, "cam03": 0.8, "cam04": 1.2}     # above 1 is not clipped
    for cam_id, value in camera_scores.items():
        for f in range(F_COMMON - 1):
            if 0 <= f + SHIFTS[cam_id] < N_FRAMES[cam_id]:
                set_keypoint(pose2d, cam_id, f, 0, 0, score=value)
    set_keypoint(pose2d, "cam04", 12, 0, 0, shift_px=OFF_PX)           # frame 12: cam04 left out
    write_run(run.folder, pose2d)
    run_pose3d(run)
    score = read_pose3d(run.folder / "pose3d.h5").score[:, 0, 0]
    np.testing.assert_allclose(score[:3], (0.6 + 0.7 + 1.2) / 3, rtol=1e-6)       # no cam03 frame
    np.testing.assert_allclose(score[3:12], (0.6 + 0.7 + 0.8 + 1.2) / 4, rtol=1e-6)
    np.testing.assert_allclose(score[12], (0.6 + 0.7 + 0.8) / 3, rtol=1e-6)
    np.testing.assert_allclose(score[13:20], (0.6 + 0.7 + 0.8 + 1.2) / 4, rtol=1e-6)
    assert np.isnan(score[20])


def test_no_person_gives_an_empty_person_axis(run):
    write_run(run.folder, ids=make_ids(persons=False))
    record = run_pose3d(run)
    pose3d = read_pose3d(run.folder / "pose3d.h5")
    assert pose3d.points.shape == (F_COMMON, 0, K, 3) and pose3d.camera_state.shape == (F_COMMON, 0, C, K)
    assert record.qa["points"]["person_seen"] == 0 and record.qa["residual_m"] == {"median": None, "p95": None}


# --- refusals and failures ------------------------------------------------------------------------

def _assert_failed(run, match):
    with pytest.raises(ValueError, match=match):
        run_pose3d(run)
    assert not (run.folder / "pose3d.h5").exists()
    record = read_run_record(run.folder / "records" / "pose3d.json")
    assert record.status == "failed" and record.outputs == {} and record.fingerprint is None
    assert len(record.warnings) == 1 and record.warnings[0].startswith("ValueError: ")
    with pytest.raises(ValueError, match=match):
        fingerprint_of(run)


def test_camera_missing_from_the_calibration_is_refused(run):
    run.calibration.unlink()
    make_calibration(run.calibration, cameras=("cam01", "cam02", "cam04"))
    _assert_failed(run, r"cameras \['cam03'\] of .*ids\.h5 are not in .*calibration\.json")


def test_camera_missing_from_pose2d_is_refused(run):
    pose2d = make_pose2d()
    del pose2d.cameras["cam03"]
    write_pose2d_and_record(run.folder, pose2d)
    _assert_failed(run, r"cameras \['cam03'\] of .*ids\.h5 are not in .*pose2d\.h5")


def test_ids_frame_beyond_the_pose2d_video_is_refused(run):
    pose2d = make_pose2d()
    cam = pose2d.cameras["cam04"]
    pose2d.cameras["cam04"] = dataclasses.replace(
        cam, **{name: getattr(cam, name)[:15] for name in ("n_detections", "keypoints", "keypoint_scores", "bboxes",
                                                           "bbox_scores", "bbox_source")})
    write_pose2d_and_record(run.folder, pose2d)
    _assert_failed(run, r"gives cam04 frame 15 at common frame 15, but cam04 has 15 frames in .*pose2d\.h5")


def test_ids_detection_on_an_empty_pose2d_slot_is_refused(run):
    pose2d = make_pose2d()
    cam = pose2d.cameras["cam02"]
    g = 5 + SHIFTS["cam02"]                                            # common frame 5
    cam.n_detections[g] = 1                                            # slot 1 (person A) is emptied
    cam.keypoints[g, 1], cam.keypoint_scores[g, 1], cam.bboxes[g, 1] = np.nan, np.nan, np.nan
    cam.bbox_source[g, 1] = -1
    write_pose2d_and_record(run.folder, pose2d)
    _assert_failed(run, r"gives person 0 detection 1 of cam02 at common frame 5 \(cam02 frame 7\), but that frame "
                        r"has 1 detection\(s\) in .*pose2d\.h5")


def test_failure_after_writing_leaves_no_pose3d_h5_and_a_failed_record(run, monkeypatch):
    def hashing_fails_on_the_output(path):
        if Path(path).name == "pose3d.h5":
            assert Path(path).is_file()                    # the output was written before this failure
            raise OSError("hashing failed")
        return sha256_file(path)

    monkeypatch.setattr(pose3d_stage, "sha256_file", hashing_fails_on_the_output)
    with pytest.raises(OSError, match="hashing failed"):
        run_pose3d(run)
    assert not (run.folder / "pose3d.h5").exists()
    record = read_run_record(run.folder / "records" / "pose3d.json")
    assert record.status == "failed" and record.outputs == {} and record.warnings == ["OSError: hashing failed"]
    assert record.fingerprint is not None and set(record.inputs) == {"pose2d", "ids", "calibration"}


@pytest.mark.parametrize("existing", ["pose3d.h5", "records/pose3d.json"])
def test_pose3d_run_refuses_its_own_existing_files(run, existing):
    (run.folder / "records").mkdir(exist_ok=True)
    (run.folder / existing).write_bytes(b"earlier")
    with pytest.raises(ValueError, match="already exists; not overwriting"):
        run_pose3d(run)
    assert (run.folder / existing).read_bytes() == b"earlier"


def test_second_run_in_the_same_folder_is_refused(run):
    run_pose3d(run)
    before = sha256_file(run.folder / "pose3d.h5")
    with pytest.raises(ValueError, match="already exists; not overwriting"):
        run_pose3d(run)
    assert sha256_file(run.folder / "pose3d.h5") == before


def test_pose3d_run_public_signatures():
    run_parameters = inspect.signature(pose3d_stage.pose3d_run).parameters
    assert list(run_parameters) == ["videos", "output_dir", "config", "device", "workers", "video_hashes",
                                    "calibration", "sync"]
    assert run_parameters["device"].default == "cuda" and run_parameters["workers"].default is None
    assert list(inspect.signature(pose3d_stage.pose3d_run_fingerprint).parameters) == [
        "videos", "output_dir", "config", "video_hashes", "calibration", "sync"]


# --- the fingerprint ------------------------------------------------------------------------------

def test_pose3d_run_fingerprint_equals_the_recorded_one_and_follows_its_inputs(run, tmp_path, monkeypatch):
    record = run_pose3d(run, {"min_cameras_to_solve": 2})
    config = {"min_cameras_to_solve": 2}
    assert fingerprint_of(run, config) == record.fingerprint
    assert pose3d_run_fingerprint({"cam01": "x.mp4"}, run.folder, config, {"cam01": "f" * 64}, run.calibration,
                                  sync=tmp_path / "sync.json") == record.fingerprint      # unused arguments
    assert fingerprint_of(run) != record.fingerprint                                    # a parameter
    assert fingerprint_of(run, {"min_cameras_to_solve": 2, "residual_threshold_m": 0.1}) == record.fingerprint
    moved = Run(run.folder, make_calibration(tmp_path / "moved.json", translation_shift=0.01))
    assert fingerprint_of(moved, config) != record.fingerprint                          # the calibration
    write_run(run.folder)                                                               # same content: same files
    assert fingerprint_of(run, config) == record.fingerprint
    with monkeypatch.context() as m:
        m.setitem(FIXED["pose3d"]["keypoint_score"], "value", 0.4)                      # the fixed value
        assert fingerprint_of(run, config) != record.fingerprint
    assert fingerprint_of(run, config) == record.fingerprint
    ids = make_ids()
    ids.pair_cost[ids.n_pairs > 0] = 0.001                                              # ids.h5 changed
    write_ids(run.folder / "ids.h5", ids)
    assert fingerprint_of(run, config) != record.fingerprint
    write_run(run.folder)
    pose2d = make_pose2d()
    pose2d.cameras["cam04"].keypoint_scores[0, 0, 0] = 0.7                             # pose2d.h5 changed
    write_pose2d_and_record(run.folder, pose2d)
    assert fingerprint_of(run, config) != record.fingerprint


LIBRARIES = {"opencv": "4.11.0", "scipy": "1.14.1", "numpy": "2.4.6"}
INPUT_HASHES = {"pose2d": "a" * 64, "ids": "d" * 64, "calibration": "b" * 64}


def test_pose3d_fingerprint_ignores_sources_and_recorded_only_libraries():
    p, fixed = pose3d_parameters({}), fixed_values()
    base = pose3d_fingerprint(INPUT_HASHES, p, fixed, LIBRARIES)
    user = {k: dict(v, source="user") for k, v in p.items()}
    elsewhere = {k: dict(v, source="elsewhere") for k, v in fixed.items()}
    assert pose3d_fingerprint(INPUT_HASHES, user, elsewhere, dict(LIBRARIES, numpy="1.0", scipy="1.0")) == base
    assert pose3d_fingerprint(INPUT_HASHES, p, fixed, dict(LIBRARIES, opencv="4.12.0")) != base


def test_pose3d_fingerprint_value_pinned():
    # Value recomputed on 2026-12-17 (session 7c): the parameter min_cameras renamed min_cameras_to_solve (the name
    # enters the fingerprint); value, rule and SPEC_VERSION 0.1 unchanged. Before: sha256:e31df91fb6383352b2cd71a81e6
    # d51752081919e284248ab1887df56e95038bb (session 5f code). Moving defaults or fixed values between files must not
    # change it.
    p, fixed = pose3d_parameters({}), fixed_values()
    assert pose3d_fingerprint(INPUT_HASHES, p, fixed, LIBRARIES) == (
        "sha256:eacd2f2c22d80d56a04c8cad7333b3c731b3ce99aa675a6f005ec9aa9a273f8a")
