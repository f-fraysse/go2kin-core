import json

import numpy as np
import pytest

from go2kin_core.formats.pose2d_formats import read_pose2d
from go2kin_core.formats.run_record import read_run_record
from go2kin_core.methods.boxes import propagated_boxes
from go2kin_core.methods.pose2d_methods import estimate_poses
from go2kin_core.pipeline import pose2d_stage
from go2kin_core.pipeline.method_parameters import FIXED
from go2kin_core.pipeline.pose2d_stage import (
    _pose2d_run,
    _pose2d_run_fingerprint,
    check_providers,
    check_session_shapes,
    mask_low_score_keypoints,
    pad_detections,
    pose2d_fingerprint,
    pose2d_parameters,
    poses_without_box,
)
from tests.pipeline import fakes
from tests.pipeline.fakes import RECORDER_IMAGE_SIZE, TWO_BOXES, Recorder, frames

FIXED_POSE2D = FIXED["pose2d"]
BOX_EXPANSION = FIXED_POSE2D["box_expansion"]["value"]
BOX_KEYPOINT_SCORE = FIXED_POSE2D["box_keypoint_score"]["value"]
RULE = (BOX_EXPANSION, BOX_KEYPOINT_SCORE, RECORDER_IMAGE_SIZE)     # the last three arguments of estimate_poses


def test_pad_detections_bbox_source_and_n_detections():
    rec = Recorder({0: TWO_BOXES, 3: TWO_BOXES[:1]})
    out = estimate_poses(frames(5), rec.detector, rec.pose, 3, *RULE)
    a = pad_detections(out, fakes.K)
    np.testing.assert_array_equal(a["n_detections"], [2, 2, 2, 1, 1])
    np.testing.assert_array_equal(a["bbox_source"], [[1, 1], [0, 0], [0, 0], [1, -1], [0, -1]])
    assert np.all(np.isnan(a["keypoints"][3, 1])) and np.all(np.isnan(a["bboxes"][4, 1]))
    assert np.all(np.isnan(a["bbox_scores"]))
    assert a["keypoints"].dtype == np.float32 and a["bbox_source"].dtype == np.int8


def test_pad_detections_no_detection_at_all():
    out = estimate_poses(frames(3), Recorder({}).detector, None, 1, *RULE)
    a = pad_detections(out, 26)
    assert a["keypoints"].shape == (3, 0, 26, 2)
    np.testing.assert_array_equal(a["n_detections"], [0, 0, 0])


def test_poses_without_box_counts_the_poses_dropped_between_detector_frames():
    # frame 0: two detector boxes; pose 0 scores under box_keypoint_score, so it gets no box on frame 1;
    # frame 4: the detector again (two boxes), and pose 0 is dropped again on frame 5
    def pose(frame, boxes):
        keypoints, scores = fakes.fake_pose(frame, boxes)
        scores[np.isclose(np.asarray(boxes)[:, 0], TWO_BOXES[0][0])] = 0.1
        return keypoints, scores

    rec = Recorder({0: TWO_BOXES, 4: TWO_BOXES})
    out = estimate_poses(frames(7), rec.detector, pose, 4, *RULE)
    a = pad_detections(out, fakes.K)
    np.testing.assert_array_equal(a["n_detections"], [2, 1, 1, 1, 2, 1, 1])
    assert poses_without_box(a["n_detections"], 4) == 2
    assert pose2d_stage.camera_qa(a, 1.0, 4)["poses_without_box"] == 2
    # a detector frame with fewer boxes than the frame before is not a dropped pose
    assert poses_without_box(np.array([2, 2, 0, 0, 1, 1]), 2) == 0
    assert poses_without_box(np.array([3, 1, 0]), 1) == 0
    assert poses_without_box(np.array([], dtype=np.int32), 4) == 0


def test_mask_low_score_keypoints():
    keypoints = np.arange(12, dtype=np.float32).reshape(1, 2, 3, 2)
    scores = np.array([[[0.5, 0.0, -0.1], [np.nan, 0.2, 1e-6]]], dtype=np.float32)
    masked = mask_low_score_keypoints(keypoints, scores)
    assert np.all(np.isnan(masked[0, 0, 1])) and np.all(np.isnan(masked[0, 0, 2]))
    np.testing.assert_array_equal(masked[0, 0, 0], keypoints[0, 0, 0])
    np.testing.assert_array_equal(masked[0, 1], keypoints[0, 1])
    assert not np.isnan(keypoints).any()  # input untouched


# --- model checks -------------------------------------------------------------------------

def test_cuda_check_raises_when_only_cpu_provider():
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider|runs on"):
        check_providers(fakes.FakeSession(["CPUExecutionProvider"]), "cuda")
    with pytest.raises(RuntimeError):
        check_providers(fakes.FakeSession(["CPUExecutionProvider"]), "cuda:1")


def test_cuda_check_passes_with_cuda_provider_and_on_cpu():
    assert check_providers(fakes.FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"]), "cuda")
    assert check_providers(fakes.FakeSession(["CPUExecutionProvider"]), "cpu") == ["CPUExecutionProvider"]


class _IO:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _ShapeSession:
    def __init__(self, inputs, outputs):
        self._inputs, self._outputs = inputs, outputs

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs


def test_session_shape_check():
    facts = fakes.fake_facts("detector")
    facts.inputs = [{"name": "input", "shape": [1, 3, 640, 640], "dtype": "float32"}]
    facts.outputs = [{"name": "dets", "shape": [1, "n", 5], "dtype": "float32"}]
    check_session_shapes(_ShapeSession([_IO("input", [1, 3, 640, 640])], [_IO("dets", [1, "n", 5])]), facts)
    with pytest.raises(ValueError, match="session outputs"):
        check_session_shapes(_ShapeSession([_IO("input", [1, 3, 640, 640])], [_IO("dets", [1, "n", 6])]), facts)


# --- config and fingerprint -----------------------------------------------------------------

def test_pose2d_parameters_defaults_and_user_values():
    p = pose2d_parameters({"detection_interval": 4})
    assert p["detection_interval"] == {"value": 4, "source": "user"}
    assert p["pose_model"]["source"] == "default"
    assert pose2d_parameters({})["detection_interval"] == {"value": 4, "source": "default"}
    assert pose2d_parameters(None)["detection_interval"] == {"value": 4, "source": "default"}


@pytest.mark.parametrize("config, match", [
    ({"detection_interval": 0}, "detection_interval"),
    ({"tracking": True}, "unknown keys"),
    ({"pose_model": ""}, "pose_model"),
])
def test_pose2d_parameters_rejected(config, match):
    with pytest.raises(ValueError, match=match):
        pose2d_parameters(config)


SOFTWARE = {"go2kin_core": "0.1.0.dev0", "git_commit": "abc", "git_dirty": False,
            "python": "3.11.9", "numpy": "2.4.6", "h5py": "3.16.0", "av": "18.1.1",
            "rtmlib": "0.0.16", "onnxruntime": "1.20.1", "opencv": "4.10.0",
            "onnxruntime_distributions": {"onnxruntime-gpu": "1.20.1"},
            "opencv_distributions": {"opencv-python": "4.10.0.84", "opencv-contrib-python": "4.11.0.86"}}


def test_pose2d_fingerprint_ignores_recorded_only_libraries_and_parameter_and_fixed_source():
    p = pose2d_parameters({})
    base = pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, {"detector": "1" * 64}, SOFTWARE)
    other = dict(SOFTWARE, python="3.12.0", numpy="1.26.0", h5py="3.0.0",
                 go2kin_core="9", git_commit="def", git_dirty=True,
                 onnxruntime_distributions={"onnxruntime": "1.20.1"}, opencv_distributions={})
    assert pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, {"detector": "1" * 64}, other) == base
    user = {k: dict(v, source="user") for k, v in p.items()}
    assert pose2d_fingerprint({"cam01": "a" * 64}, user, FIXED_POSE2D, {"detector": "1" * 64}, SOFTWARE) == base
    other_source = {k: dict(v, source="elsewhere") for k, v in FIXED_POSE2D.items()}
    assert pose2d_fingerprint({"cam01": "a" * 64}, p, other_source, {"detector": "1" * 64}, SOFTWARE) == base
    changed = dict(SOFTWARE, opencv="5.1.0")
    assert pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, {"detector": "1" * 64}, changed) != base


MODEL_HASHES = {"detector": "1" * 64, "pose": "2" * 64}


def test_pose2d_fingerprint_ignores_model_urls():
    p = pose2d_parameters({})
    moved = pose2d_parameters({"detector_model": "https://example.org/weights/det.zip",
                               "pose_model": "https://example.org/weights/pose.zip"})
    assert (pose2d_fingerprint({"cam01": "a" * 64}, moved, FIXED_POSE2D, MODEL_HASHES, SOFTWARE)
            == pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, MODEL_HASHES, SOFTWARE))


def test_pose2d_fingerprint_follows_model_hashes():
    p = pose2d_parameters({})
    other = dict(MODEL_HASHES, pose="3" * 64)
    assert (pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, other, SOFTWARE)
            != pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, MODEL_HASHES, SOFTWARE))


def test_pose2d_fingerprint_value_pinned():
    # Value recomputed on 2026-12-14 (session 6b): the fixed value box_keypoint_score added and SPEC_VERSION 0.2, for
    # the new rule for boxes rebuilt between detector frames. Before: sha256:3d1ff19f5a8a0465414e7da11412c1cfa17bd354316
    # 012a58c2496eeb30e1cc3 (2026-12-08, when the fixed values entered the fingerprint), and before that
    # sha256:b1e2518720df4cbbd11602613e4bfc3bb934e6b2c391f9e3844f7dd557574b54 (session-3a code, commit 1e19fb8).
    # Moving defaults or fixed values between files must not change it.
    # 2026-12-14 (session 6c): default detection_interval 1 -> 4; the value at explicit interval 1 is unchanged, so
    # runs made at interval 1 stay current, and the defaults now give the value at interval 4.
    one = pose2d_parameters({"detection_interval": 1})
    assert (pose2d_fingerprint({"cam01": "a" * 64}, one, FIXED_POSE2D, MODEL_HASHES, SOFTWARE)
            == "sha256:5960ce492d6f05f0a6812902a15d28452ad369eb3f43cd3c8cd66c01478166ac")
    p = pose2d_parameters({})
    assert (pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, MODEL_HASHES, SOFTWARE)
            == "sha256:3b9f926b3f16907a7dde36acefebecd1d42f3bffc5dbd3e5c88e119214ff7bda")


def test_pose2d_fingerprint_follows_detection_interval():
    one, four = pose2d_parameters({"detection_interval": 1}), pose2d_parameters({"detection_interval": 4})
    assert (pose2d_fingerprint({"cam01": "a" * 64}, one, FIXED_POSE2D, MODEL_HASHES, SOFTWARE)
            != pose2d_fingerprint({"cam01": "a" * 64}, four, FIXED_POSE2D, MODEL_HASHES, SOFTWARE))


def test_pose2d_fingerprint_follows_box_expansion():
    p = pose2d_parameters({})
    other = {**FIXED_POSE2D, "box_expansion": dict(FIXED_POSE2D["box_expansion"], value=1.5)}
    assert (pose2d_fingerprint({"cam01": "a" * 64}, p, other, MODEL_HASHES, SOFTWARE)
            != pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, MODEL_HASHES, SOFTWARE))


def test_pose2d_fingerprint_follows_box_keypoint_score():
    p = pose2d_parameters({})
    other = {**FIXED_POSE2D, "box_keypoint_score": dict(FIXED_POSE2D["box_keypoint_score"], value=0.5)}
    assert (pose2d_fingerprint({"cam01": "a" * 64}, p, other, MODEL_HASHES, SOFTWARE)
            != pose2d_fingerprint({"cam01": "a" * 64}, p, FIXED_POSE2D, MODEL_HASHES, SOFTWARE))


# --- the whole stage, with fakes in spawned workers -----------------------------------------------

def make_videos(tiny_video, tmp_path, n_frames=(9, 7)):
    return {f"cam{i + 1:02d}": tiny_video(tmp_path / "videos" / f"trial_cam{i + 1:02d}.mp4", n_frames=n)
            for i, n in enumerate(n_frames)}


def test_pose2d_run_round_trip_with_fakes(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path)
    out_dir = tmp_path / "run"
    record = _pose2d_run(videos, out_dir, {"detection_interval": 2}, "cpu", None, None,
                     resolve=fakes.fake_resolve, build=fakes.fake_build)

    pose = read_pose2d(out_dir / "pose2d.h5")
    assert pose.keypoint_set == "FAKE_3" and pose.keypoint_names == fakes.NAMES
    cam = pose.cameras["cam01"]
    assert cam.n_frames == 9 and cam.video_file == "trial_cam01.mp4" and cam.image_size == (64, 48)
    # detector frames 0, 2, 4, 6, 8 -> index % 3 = 0, 2, 1, 0, 2 -> 2, 0, 1, 2, 0 boxes; odd frames propagate
    np.testing.assert_array_equal(cam.n_detections, [2, 2, 0, 0, 1, 1, 2, 2, 0])
    np.testing.assert_array_equal(cam.bbox_source[:, 0], [1, 0, -1, -1, 1, 0, 1, 0, -1])
    # score 0 keypoint: NaN in the file, score kept; other keypoints finite
    assert np.all(np.isnan(cam.keypoints[0, :, fakes.LOW_SCORE_KEYPOINT]))
    assert np.all(cam.keypoint_scores[0, :, fakes.LOW_SCORE_KEYPOINT] == 0.0)
    assert np.all(np.isfinite(cam.keypoints[0, :, 0]))
    # frame 1 propagated from frame 0's raw keypoints and scores; the invented low-score location is left out
    raw0, scores0 = fakes.fake_pose(None, cam.bboxes[0].astype(np.float64))
    expected, has_box = propagated_boxes(raw0, scores0, BOX_KEYPOINT_SCORE, BOX_EXPANSION, cam.image_size)
    assert has_box.all()
    np.testing.assert_allclose(cam.bboxes[1], expected, rtol=1e-6)

    back = read_run_record(out_dir / "records" / "pose2d.json")
    assert back == record and back.status == "completed" and back.stage == "pose2d"
    assert back.run_id == "run"                          # the run ID is the folder's name
    assert back.fingerprint.startswith("sha256:")
    assert back.inputs["videos"]["cam01"]["file"] == "trial_cam01.mp4"
    assert back.models["pose"]["facts_file"] == "pose.json" and back.models["pose"]["keypoint_set"] == "FAKE_3"
    assert back.outputs == {"pose2d": {"file": "pose2d.h5", "sha256": back.outputs["pose2d"]["sha256"]}}
    assert back.parameters["detection_interval"] == {"value": 2, "source": "user"}
    assert back.fixed["box_expansion"]["value"] == 1.25
    assert back.execution["device"] == "cpu" and back.execution["workers"] == 2
    assert back.execution["gpu"] is None and back.execution["driver"] is None
    assert back.execution["providers"]["cam01"] == {"detector": ["CPUExecutionProvider"],
                                                    "pose": ["CPUExecutionProvider"]}
    assert back.software["onnxruntime_distributions"]
    assert set(back.software["opencv_distributions"]) == {"opencv-python", "opencv-contrib-python"}
    qa = back.qa["cam01"]
    assert qa["frames"] == 9 and qa["frames_with_detection"] == 6 and qa["max_detections"] == 2
    assert qa["propagated_boxes"] == 2 + 1 + 2           # frames 1, 5, 7
    assert qa["poses_without_box"] == 0
    assert qa["keypoints_nan_low_score"] == 10           # one per detection
    assert qa["mean_keypoint_score"] == pytest.approx(0.6)
    assert back.qa["cam02"]["frames"] == 7
    assert sorted(p.name for p in out_dir.iterdir()) == ["pose2d.h5", "records"]


def test_pose2d_run_record_parameters_and_fixed_pinned(tiny_video, tmp_path):
    # Record content of the session-3a code (commit 1e19fb8): moving the defaults must not change it. The fixed block
    # changed on 2026-12-14 (session 6b): box_keypoint_score added, box_expansion's source no longer says the rule
    # is rtmlib's.
    videos = make_videos(tiny_video, tmp_path, n_frames=(3,))
    record = _pose2d_run(videos, tmp_path / "run", {"detection_interval": 4}, "cpu", 1, {"cam01": "f" * 64},
                         resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert record.parameters == {
        "detection_interval": {"value": 4, "source": "user"},
        "detector_model": {"value": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                                    "yolox_x_8xb8-300e_humanart-a39d44ed.zip", "source": "default"},
        "pose_model": {"value": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                                "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip",
                       "source": "default"},
    }
    assert record.fixed == {
        "box_expansion": {
            "value": 1.25,
            "source": "the value of rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); "
                      "inherited, unchecked; used in our rule for boxes rebuilt between detector frames "
                      "(session 6b)",
        },
        "box_keypoint_score": {
            "value": 0.3,
            "source": "ours, empirical: the value pose3d uses as its keypoint gate (FIXED[\"pose3d\"]"
                      "[\"keypoint_score\"]), set separately so that the two stages stay independent; session 6b, "
                      "P01_test_new_sync cam01 (the subject cut by the image edge), detection interval 4: 41 of the "
                      "subject's detections more than 100 px from interval 1's with the previous rule (all "
                      "keypoints, not clipped), 5 with this one",
        },
    }


@pytest.mark.parametrize("config", [None, {"detection_interval": 3}])
def test_pose2d_run_fingerprint_equals_the_recorded_one(tiny_video, tmp_path, config):
    videos = make_videos(tiny_video, tmp_path, n_frames=(3, 2))
    out_dir = tmp_path / "run"
    record = _pose2d_run(videos, out_dir, config, "cpu", 1, None, resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert _pose2d_run_fingerprint(videos, out_dir, config, None, resolve=fakes.fake_resolve) == record.fingerprint
    hashes = {cam_id: v["sha256"] for cam_id, v in record.inputs["videos"].items()}
    assert _pose2d_run_fingerprint(videos, out_dir, config, hashes, resolve=fakes.fake_resolve) == record.fingerprint


def test_pose2d_run_uses_given_video_hashes(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(3,))
    record = _pose2d_run(videos, tmp_path / "run", None, "cpu", 1, {"cam01": "f" * 64},
                     resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert record.inputs["videos"]["cam01"]["sha256"] == "f" * 64
    assert read_pose2d(tmp_path / "run" / "pose2d.h5").cameras["cam01"].video_sha256 == "f" * 64


def test_pose2d_run_failing_camera_gives_failed_record_and_no_output(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(4,))
    broken = tmp_path / "videos" / "trial_cam02.mp4"
    broken.write_bytes(b"this is not a video")
    videos["cam02"] = broken
    out_dir = tmp_path / "run"
    with pytest.raises(RuntimeError, match=r"pose2d failed for \['cam02'\]"):
        _pose2d_run(videos, out_dir, None, "cpu", None, None, resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert not (out_dir / "pose2d.h5").exists()
    record = read_run_record(out_dir / "records" / "pose2d.json")
    assert record.status == "failed" and record.outputs == {}
    assert len(record.warnings) == 1 and record.warnings[0].startswith("cam02: ")


def test_pose2d_run_failing_detector_gives_failed_record(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(3,))
    with pytest.raises(RuntimeError, match="detector exploded"):
        _pose2d_run(videos, tmp_path / "run", None, "cpu", 1, None,
                resolve=fakes.fake_resolve, build=fakes.fake_build_failing_detector)
    data = json.loads((tmp_path / "run" / "records" / "pose2d.json").read_text(encoding="utf-8"))
    assert data["status"] == "failed" and "detector exploded" in data["warnings"][0]
    assert not (tmp_path / "run" / "pose2d.h5").exists()


def test_pose2d_run_failure_after_write_leaves_record_only(tiny_video, tmp_path, monkeypatch):
    videos = make_videos(tiny_video, tmp_path, n_frames=(3,))
    out_dir = tmp_path / "run"

    def hashing_fails(path):
        # video_hashes is given, so only the output is hashed: pose2d.h5 must already exist here
        assert (out_dir / "pose2d.h5").is_file()
        raise OSError("hashing failed")

    monkeypatch.setattr(pose2d_stage, "sha256_file", hashing_fails)
    with pytest.raises(OSError, match="hashing failed"):
        _pose2d_run(videos, out_dir, None, "cpu", 1, {"cam01": "f" * 64},
                    resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert [p.name for p in out_dir.iterdir()] == ["records"]
    assert [p.name for p in (out_dir / "records").iterdir()] == ["pose2d.json"]
    record = read_run_record(out_dir / "records" / "pose2d.json")
    assert record.status == "failed" and record.outputs == {}
    assert record.warnings == ["OSError: hashing failed"]


def test_pose2d_run_in_a_folder_that_holds_other_files(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(2,))
    out_dir = tmp_path / "2026-12-09T14-05-12"
    (out_dir / "inputs").mkdir(parents=True)
    (out_dir / "inputs" / "calibration.json").write_text("{}")
    (out_dir / "records").mkdir()
    (out_dir / "records" / "other.json").write_text("{}")
    record = _pose2d_run(videos, out_dir, None, "cpu", 1, None, resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert record.status == "completed" and record.run_id == "2026-12-09T14-05-12"
    assert (out_dir / "inputs" / "calibration.json").read_text() == "{}"
    assert sorted(p.name for p in (out_dir / "records").iterdir()) == ["other.json", "pose2d.json"]


@pytest.mark.parametrize("existing", [["pose2d.h5"], ["records/pose2d.json"], ["pose2d.h5", "records/pose2d.json"]])
def test_pose2d_run_refuses_its_own_existing_files(tiny_video, tmp_path, existing):
    videos = make_videos(tiny_video, tmp_path, n_frames=(2,))
    out_dir = tmp_path / "run"
    (out_dir / "records").mkdir(parents=True)
    for name in existing:
        (out_dir / name).write_bytes(b"earlier")
    with pytest.raises(ValueError, match="already exists; not overwriting"):
        _pose2d_run(videos, out_dir, None, "cpu", 1, None, resolve=fakes.fake_resolve, build=fakes.fake_build)
    for name in existing:
        assert (out_dir / name).read_bytes() == b"earlier"
    assert sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()) == sorted(existing)


def test_pose2d_run_public_signature():
    import inspect

    params = inspect.signature(pose2d_stage.pose2d_run).parameters
    assert list(params) == ["videos", "output_dir", "config", "device", "workers", "video_hashes"]
    assert params["device"].default == "cuda" and params["workers"].default is None


def test_gpu_info_on_cpu_is_null():
    assert pose2d_stage.gpu_info("cpu") == (None, None)
