"""The ids stage on a synthetic run folder with known answers.

Scene: two people walking in front of the four synthetic cameras (tests/methods/synthetic_cameras.py),
rendered exactly through the forward camera model, at 50 fps. cam02 starts 2 frames before the
reference cam01 (offset +0.04 s), cam03 starts 3 frames after it (offset -0.06 s), and the
cameras have different frame counts, so the common timeline has frames where a camera has no
frame at both ends. cam01 also holds a duplicate of person A in every frame.
"""

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest

from go2kin_core.formats.calibration import Calibration, Camera, rotation_vector_from_matrix, write_calibration
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ids_formats import read_ids
from go2kin_core.formats.model_facts import ModelFacts
from go2kin_core.formats.pose2d_formats import Pose2d, Pose2dCamera, write_pose2d
from go2kin_core.formats.run_record import RunRecord, read_run_record, write_run_record
from go2kin_core.formats.sync import Sync, write_sync
from go2kin_core.methods.boxes import box_from_keypoints
from go2kin_core.pipeline import ids_stage
from go2kin_core.pipeline.ids_stage import (
    _ids_run,
    _ids_run_fingerprint,
    common_timeline,
    fixed_values,
    ids_fingerprint,
    ids_parameters,
)
from go2kin_core.pipeline.method_parameters import DEFAULTS
from tests.methods.synthetic_cameras import IMAGE_SIZE, square_cameras, world_to_pixels
from tests.methods.synthetic_scene import K_KEYPOINTS, person

FPS = 50.0
CAMERAS = ["cam01", "cam02", "cam03", "cam04"]
OFFSETS_S = {"cam01": 0.0, "cam02": 0.04, "cam03": -0.06, "cam04": 0.0}
SHIFTS = {"cam01": 0, "cam02": 2, "cam03": -3, "cam04": 0}       # round(offset * fps)
N_FRAMES = {"cam01": 20, "cam02": 22, "cam03": 18, "cam04": 20}
F_COMMON = 21                                                    # max(n - shift): cam03, 18 + 3
NAMES = [f"k{i}" for i in range(K_KEYPOINTS)]
ASSOCIATION_NAMES = NAMES[2:]                                    # the 12 limb joints of the synthetic body
POSE_SHA256 = "2" * 64
# Slot of person A and B in each camera (cam02 and cam04 list B first); cam01 slot 2 is A's duplicate.
SLOTS = {"cam01": (0, 1), "cam02": (1, 0), "cam03": (0, 1), "cam04": (1, 0)}


def people_at(common_frame):
    """3D joints (2, K, 3) of person A and B at a common frame (may be outside the timeline)."""
    t = common_frame / FPS
    return np.stack([person(-1.0 + 0.8 * t, -0.6), person(1.0 - 0.8 * t, 0.6, yaw_deg=180.0)])


def fake_find_facts(sha256, names=ASSOCIATION_NAMES):
    if sha256 != POSE_SHA256:
        raise ValueError(f"no model facts file for a model with SHA-256 {sha256}: unknown model file")
    return ModelFacts(name="fake pose", role="pose", url="https://example.org/pose.zip", file="pose.onnx",
                      sha256=POSE_SHA256, input_size=(64, 64), inputs=[], outputs=[], facts_file="pose.json",
                      data={"association_keypoints": {"value": list(names), "source": "tests"}})


def make_pose2d(fps=None):
    """Pose2d of the scene; fps: optional camera ID -> frame rate override."""
    K, dist, _, _, P = square_cameras()
    cameras = {}
    for c, cam_id in enumerate(CAMERAS):
        n = N_FRAMES[cam_id]
        D = 3 if cam_id == "cam01" else 2
        keypoints = np.full((n, D, K_KEYPOINTS, 2), np.nan, dtype=np.float32)
        scores = np.full((n, D, K_KEYPOINTS), np.nan, dtype=np.float32)
        for g in range(n):                                       # the camera's own frame g
            pixels = world_to_pixels(people_at(g - SHIFTS[cam_id]), K[c:c + 1], dist[c:c + 1], P[c:c + 1])[0]
            a, b = SLOTS[cam_id]
            keypoints[g, a], keypoints[g, b] = pixels[0], pixels[1]
            scores[g, :2] = 0.9
            if cam_id == "cam01":                                # A detected twice, 1.5 px off, lower score
                keypoints[g, 2] = pixels[0] + 1.5
                scores[g, 2] = 0.8
        filled = ~np.isnan(scores[:, :, 0])
        boxes = np.full((n, D, 4), np.nan, dtype=np.float32)
        boxes[filled] = box_from_keypoints(keypoints[filled].astype(np.float64), 1.25)
        cameras[cam_id] = Pose2dCamera(
            n_detections=filled.sum(axis=1).astype(np.int32), keypoints=keypoints, keypoint_scores=scores,
            bboxes=boxes, bbox_scores=np.full((n, D), np.nan, dtype=np.float32),
            bbox_source=np.where(filled, 1, -1).astype(np.int8), image_size=IMAGE_SIZE,
            fps=(fps or {}).get(cam_id, FPS), video_sha256=f"{c + 1}" * 64, video_file=f"trial_{cam_id}.mp4")
    return Pose2d(keypoint_set="SYNTH_14", keypoint_names=list(NAMES), cameras=cameras)


def write_pose2d_and_record(run, pose2d):
    """pose2d.h5 and a records/pose2d.json describing it, naming the fake pose model."""
    (run / "records").mkdir(parents=True, exist_ok=True)
    write_pose2d(run / "pose2d.h5", pose2d)
    record = RunRecord(stage="pose2d", spec_version="0.1", run_id=run.name, status="completed",
                       started_at="2026-12-11T10:00:00+10:30", finished_at="2026-12-11T10:00:00+10:30",
                       duration_s=0.0, inputs={}, parameters={}, fingerprint="sha256:" + "0" * 64,
                       outputs={"pose2d": {"file": "pose2d.h5", "sha256": sha256_file(run / "pose2d.h5")}},
                       models={"pose": {"facts_file": "pose.json", "sha256": POSE_SHA256}})
    write_run_record(run / "records" / "pose2d.json", record)


def make_calibration(path, cameras=CAMERAS, translation_shift=0.0):
    K, dist, R, t, _ = square_cameras()
    write_calibration(path, Calibration(cameras={
        cam_id: Camera(size=IMAGE_SIZE, model="brown_conrady", matrix=K[c], distortions=dist[c],
                       estimated_coefficients=["k1", "k2", "p1", "p2", "k3"], rotation=rotation_vector_from_matrix(R[c]),
                       translation=t[c] + translation_shift)
        for c, cam_id in enumerate(CAMERAS) if cam_id in cameras}, created_by="tests",
        created_at="2026-12-11T10:00:00+10:30"))
    return path


@dataclasses.dataclass
class Run:
    folder: Path
    calibration: Path
    sync: Path


@pytest.fixture
def run(tmp_path):
    """A run folder after pose2d: pose2d.h5, records/pose2d.json, inputs/calibration.json and sync.json."""
    folder = tmp_path / "run"
    write_pose2d_and_record(folder, make_pose2d())
    (folder / "inputs").mkdir()
    write_sync(folder / "inputs" / "sync.json", Sync(status="synced", method="supplied", reference_camera="cam01",
                                                     offsets_s=dict(OFFSETS_S)))
    return Run(folder=folder, calibration=make_calibration(folder / "inputs" / "calibration.json"),
               sync=folder / "inputs" / "sync.json")


def run_ids(run, config=None, find_facts=fake_find_facts):
    return _ids_run({}, run.folder, config, "cpu", None, None, run.calibration, run.sync, find_facts=find_facts)


def fingerprint_of(run, config=None):
    return _ids_run_fingerprint({}, run.folder, config, None, run.calibration, run.sync, find_facts=fake_find_facts)


# --- config ---------------------------------------------------------------------------------------

def test_ids_parameters_defaults_and_user_values():
    p = ids_parameters({"track_memory_s": 2})
    assert p["track_memory_s"] == {"value": 2, "source": "user"}
    assert p["pair_threshold_rad"] == {"value": DEFAULTS["ids"]["pair_threshold_rad"], "source": "default"}
    assert set(p) == set(DEFAULTS["ids"])
    assert ids_parameters(None) == ids_parameters({})


@pytest.mark.parametrize("config, match", [
    ({"tracking": 1.0}, "unknown keys"),
    ({"pair_threshold_rad": 0}, "pair_threshold_rad"),
    ({"track_distance_m": -0.5}, "track_distance_m"),
    ({"min_time_seen_s": float("nan")}, "min_time_seen_s"),
    ({"track_memory_s": float("inf")}, "track_memory_s"),
    ({"duplicate_threshold": True}, "duplicate_threshold"),
    ({"duplicate_threshold": "0.1"}, "duplicate_threshold"),
])
def test_ids_parameters_rejected(config, match):
    with pytest.raises(ValueError, match=match):
        ids_parameters(config)


# --- the common timeline --------------------------------------------------------------------------

def test_common_timeline_runs_to_the_last_camera_and_marks_missing_frames():
    frames = common_timeline([4, 6, 3], [0, 2, -2])
    assert frames.dtype == np.int32 and frames.shape == (5, 3)       # max(4, 6 - 2, 3 + 2) = 5
    np.testing.assert_array_equal(frames, [[0, 2, -1], [1, 3, -1], [2, 4, 0], [3, 5, 1], [-1, -1, 2]])
    assert common_timeline([2, 3], [5, 4]).shape == (0, 2)


# --- the stage on the synthetic scene -------------------------------------------------------------

def test_ids_run_finds_the_two_people_the_duplicate_and_the_timeline(run):
    record = run_ids(run)
    assert record.status == "completed" and record.stage == "ids" and record.run_id == "run"
    ids = read_ids(run.folder / "ids.h5")
    assert ids.cameras == CAMERAS and ids.fps == FPS

    expected_frames = np.array([[f + SHIFTS[c] if 0 <= f + SHIFTS[c] < N_FRAMES[c] else -1 for c in CAMERAS]
                                for f in range(F_COMMON)])
    np.testing.assert_array_equal(ids.camera_frame, expected_frames)
    assert expected_frames[0, 2] == -1 and expected_frames[-1, 0] == -1       # -1 at both ends

    # Person 0 is A, person 1 is B (equal frames seen and first frame: A's track is older).
    expected = np.full((F_COMMON, 2, 4), -1)
    for c, cam_id in enumerate(CAMERAS):
        for p in range(2):
            expected[:, p, c] = np.where(expected_frames[:, c] >= 0, SLOTS[cam_id][p], -1)
    expected[(expected_frames >= 0).sum(axis=1) < 2] = -1                 # one camera only: no person
    np.testing.assert_array_equal(ids.ids, expected)
    assert np.all(ids.ids[F_COMMON - 1] == -1)                               # only cam03 has frame 20

    duplicate_of = np.full((F_COMMON, 4, 3), -1)
    duplicate_of[expected_frames[:, 0] >= 0, 0, 2] = SLOTS["cam01"][0]
    np.testing.assert_array_equal(ids.duplicate_of, duplicate_of)
    seen = np.any(ids.ids >= 0, axis=2)
    assert np.all(ids.n_pairs[seen] >= 1) and np.all(ids.pair_cost[seen] < 1e-6)

    qa = record.qa
    assert qa["n_frames"] == F_COMMON and qa["fps"] == FPS
    assert qa["duplicates_marked"] == {"cam01": 20, "cam02": 0, "cam03": 0, "cam04": 0}
    assert qa["frames_by_person_count"] == {"0": 1, "1": 0, "2": 20, "3_or_more": 0}
    assert qa["tracks"] == [{"first_frame": 0, "last_frame": 19, "frames_seen": 20}] * 2
    assert qa["unassigned_detections"] == {"cam01": 0, "cam02": 0, "cam03": 2, "cam04": 0}   # frame 20
    assert qa["mean_cameras_per_person"] == pytest.approx((2 * 3 * 3 + 2 * 4 * 17) / 40)
    assert qa["same_camera_conflicts"] == 0 and qa["points_not_undistorted"] == 0
    assert qa["short_tracks_removed"] == {"tracks": 0, "frames": 0}
    assert qa["pair_threshold_px"] == pytest.approx(DEFAULTS["ids"]["pair_threshold_rad"] * 1400.0)
    assert qa["pair_cost_px"]["focal_length_px"] == 1400.0 and qa["longest_gap_bridged_frames"] == 0
    assert record.warnings == []

    assert set(record.inputs) == {"pose2d", "calibration", "sync"}
    assert record.inputs["pose2d"] == {"file": "pose2d.h5", "sha256": sha256_file(run.folder / "pose2d.h5")}
    assert record.outputs == {"ids": {"file": "ids.h5", "sha256": sha256_file(run.folder / "ids.h5")}}
    assert record.models == {} and record.execution == {}
    assert record.fixed["association_keypoints"] == {"value": ASSOCIATION_NAMES, "source": "model facts pose.json: tests"}
    assert set(record.software) >= {"scipy", "opencv", "numpy", "python", "git_commit"}
    assert read_run_record(run.folder / "records" / "ids.json") == record


def test_ids_run_fingerprint_equals_the_recorded_one_and_follows_its_inputs(run, tmp_path):
    record = run_ids(run, {"track_memory_s": 2.0})
    assert fingerprint_of(run, {"track_memory_s": 2.0}) == record.fingerprint
    assert fingerprint_of(run) != record.fingerprint                                    # a parameter
    moved = Run(run.folder, make_calibration(tmp_path / "moved.json", translation_shift=0.01), run.sync)
    assert fingerprint_of(moved, {"track_memory_s": 2.0}) != record.fingerprint         # the calibration
    write_pose2d_and_record(run.folder, make_pose2d(fps={}))                           # same content: same file
    assert fingerprint_of(run, {"track_memory_s": 2.0}) == record.fingerprint
    pose2d = make_pose2d()
    pose2d.cameras["cam04"].keypoint_scores[0, 0, 0] = 0.7                             # pose2d.h5 changed
    write_pose2d_and_record(run.folder, pose2d)
    assert fingerprint_of(run, {"track_memory_s": 2.0}) != record.fingerprint


def _assert_failed(run, match):
    with pytest.raises(ValueError, match=match):
        run_ids(run)
    assert not (run.folder / "ids.h5").exists()
    record = read_run_record(run.folder / "records" / "ids.json")
    assert record.status == "failed" and record.outputs == {} and record.fingerprint is None
    assert len(record.warnings) == 1 and record.warnings[0].startswith("ValueError: ")
    with pytest.raises(ValueError, match=match):
        fingerprint_of(run)


def test_cameras_with_different_frame_rates_are_refused(run):
    write_pose2d_and_record(run.folder, make_pose2d(fps={"cam03": 25.0}))
    _assert_failed(run, r"different frame rates \{'cam01': 50.0, 'cam02': 50.0, 'cam03': 25.0, 'cam04': 50.0\}")


def test_camera_missing_from_the_calibration_is_refused(run):
    run.calibration.unlink()
    make_calibration(run.calibration, cameras=("cam01", "cam02", "cam04"))
    _assert_failed(run, r"cameras \['cam03'\] of .*pose2d\.h5 are not in .*calibration\.json")


def test_association_keypoint_missing_from_pose2d_is_refused(run):
    def facts_with_a_nose(sha256):
        return fake_find_facts(sha256, names=ASSOCIATION_NAMES + ["nose"])

    with pytest.raises(ValueError, match=r"association keypoints \['nose'\] of pose\.json are not in the "
                                         r"keypoint_names of .*pose2d\.h5"):
        run_ids(run, find_facts=facts_with_a_nose)
    assert read_run_record(run.folder / "records" / "ids.json").status == "failed"


def test_pose2d_record_of_another_file_is_refused(run):
    record = read_run_record(run.folder / "records" / "pose2d.json")
    write_run_record(run.folder / "records" / "pose2d.json",
                     dataclasses.replace(record, outputs={"pose2d": {"file": "pose2d.h5", "sha256": "f" * 64}}))
    _assert_failed(run, "does not describe")


def test_failure_after_writing_leaves_no_ids_h5_and_a_failed_record(run, monkeypatch):
    def hashing_fails_on_the_output(path):
        if Path(path).name == "ids.h5":
            assert Path(path).is_file()                    # the output was written before this failure
            raise OSError("hashing failed")
        return sha256_file(path)

    monkeypatch.setattr(ids_stage, "sha256_file", hashing_fails_on_the_output)
    with pytest.raises(OSError, match="hashing failed"):
        run_ids(run)
    assert not (run.folder / "ids.h5").exists()
    record = read_run_record(run.folder / "records" / "ids.json")
    assert record.status == "failed" and record.outputs == {} and record.warnings == ["OSError: hashing failed"]
    assert record.fingerprint is not None and set(record.inputs) == {"pose2d", "calibration", "sync"}


@pytest.mark.parametrize("existing", ["ids.h5", "records/ids.json"])
def test_ids_run_refuses_its_own_existing_files(run, existing):
    (run.folder / existing).write_bytes(b"earlier")
    with pytest.raises(ValueError, match="already exists; not overwriting"):
        run_ids(run)
    assert (run.folder / existing).read_bytes() == b"earlier"


def test_ids_run_public_signatures():
    run_parameters = inspect.signature(ids_stage.ids_run).parameters
    assert list(run_parameters) == ["videos", "output_dir", "config", "device", "workers", "video_hashes",
                                    "calibration", "sync"]
    assert run_parameters["device"].default == "cuda" and run_parameters["workers"].default is None
    assert list(inspect.signature(ids_stage.ids_run_fingerprint).parameters) == [
        "videos", "output_dir", "config", "video_hashes", "calibration", "sync"]


# --- pinned values ------------------------------------------------------------------------------------

LIBRARIES = {"scipy": "1.14.1", "opencv": "4.11.0", "numpy": "2.4.6"}
INPUT_HASHES = {"pose2d": "a" * 64, "calibration": "b" * 64, "sync": "c" * 64}


def test_ids_fingerprint_ignores_sources_and_recorded_only_libraries():
    p, fixed = ids_parameters({}), fixed_values(ASSOCIATION_NAMES, "tests")
    base = ids_fingerprint(INPUT_HASHES, p, fixed, LIBRARIES)
    user = {k: dict(v, source="user") for k, v in p.items()}
    elsewhere = {k: dict(v, source="elsewhere") for k, v in fixed.items()}
    assert ids_fingerprint(INPUT_HASHES, user, elsewhere, dict(LIBRARIES, numpy="1.0")) == base
    assert ids_fingerprint(INPUT_HASHES, p, fixed, dict(LIBRARIES, scipy="1.15.0")) != base
    assert ids_fingerprint(INPUT_HASHES, p, fixed_values(ASSOCIATION_NAMES[:-1], "tests"), LIBRARIES) != base


def test_ids_fingerprint_value_pinned():
    # Session 4i code (SPEC_VERSION 0.3; 4g's 0.2 gave sha256:58ef13c1…, 4e's 0.1 sha256:bede1e65…).
    # Moving defaults or fixed values between files must not change it.
    p, fixed = ids_parameters({}), fixed_values(ASSOCIATION_NAMES, "tests")
    assert (ids_fingerprint(INPUT_HASHES, p, fixed, LIBRARIES)
            == "sha256:444b62e9395b151f2fce0560f0ee4630cb78a6b81cc0876330540e41a66c98bd")


def test_ids_run_record_parameters_and_fixed_pinned(run):
    # Record content of the session-4e code: moving the defaults must not change it.
    record = run_ids(run, {"track_memory_s": 2.0})
    assert record.parameters == {
        "duplicate_threshold": {"value": 0.1, "source": "default"},
        "pair_threshold_rad": {"value": 0.0076, "source": "default"},
        "track_distance_m": {"value": 0.5, "source": "default"},
        "track_memory_s": {"value": 2.0, "source": "user"},
        "min_time_seen_s": {"value": 0.1, "source": "default"},
    }
    assert record.fixed == {
        "duplicate_keypoint_score": {
            "value": 0.5,
            "source": "ours, empirical: session 4b, keypoints above 0.5 separate true duplicates from pairs of "
                      "real people; with 0.1 they overlap",
        },
        "joint_score": {
            "value": 0.1,
            "source": "ours: used in every test of sessions 4a to 4c, not varied; first taken from "
                      "RapidPoseTriangulation's visibility threshold",
        },
        "min_shared_joints": {"value": 3, "source": "ours: used in every test of sessions 4a to 4c, not varied"},
        "min_cameras": {"value": 2, "source": "the smallest number of views from which a 3D position can be computed"},
        "association_keypoints": {"value": ASSOCIATION_NAMES, "source": "model facts pose.json: tests"},
        "undistort_max_iterations": {"value": 100,
                                     "source": "methods/camera.py UNDISTORT_MAX_ITERATIONS (session 4a; docs/parameters.md)"},
        "undistort_tolerance_px": {"value": 1e-12,
                                   "source": "methods/camera.py UNDISTORT_TOLERANCE_PX (session 4a; docs/parameters.md)"},
        "round_trip_tolerance_px": {"value": 0.01,
                                    "source": "methods/camera.py ROUND_TRIP_TOLERANCE_PX (session 4a; docs/parameters.md)"},
    }
