import json
import re

import numpy as np
import pytest

from go2kin_core.formats.pose2d import read_pose2d
from go2kin_core.formats.run_record import read_run_record
from go2kin_core.methods.boxes import box_from_keypoints
from go2kin_core.pipeline import s4_pose2d
from go2kin_core.pipeline.s4_pose2d import (
    BOX_EXPANSION,
    _run_s4,
    check_providers,
    check_session_shapes,
    estimate_poses,
    mask_low_score_keypoints,
    pad_detections,
    s4_fingerprint,
    s4_parameters,
)
from tests.pipeline import fakes


class Recorder:
    """Detector and pose model fakes that record their calls; frame i is a (4, 4, 3) image filled with i."""

    def __init__(self, boxes_per_frame):
        self.boxes_per_frame = boxes_per_frame  # frame index -> list of boxes the detector returns
        self.detector_frames = []
        self.pose_calls = []                    # (frame index, boxes)
        self.pose_outputs = {}                  # frame index -> raw keypoints returned

    def detector(self, frame):
        i = int(frame[0, 0, 0])
        self.detector_frames.append(i)
        return np.array(self.boxes_per_frame.get(i, []), dtype=np.float32).reshape(-1, 4)

    def pose(self, frame, boxes):
        i = int(frame[0, 0, 0])
        assert len(boxes) > 0, "pose model called with no box"
        self.pose_calls.append((i, np.array(boxes)))
        keypoints, scores = fakes.fake_pose(frame, boxes)
        self.pose_outputs[i] = keypoints
        return keypoints, scores


def frames(n):
    return (np.full((4, 4, 3), i, dtype=np.uint8) for i in range(n))


TWO_BOXES = [[10, 10, 50, 90], [100, 20, 140, 60]]


def test_detector_runs_only_every_n_frames():
    rec = Recorder({i: TWO_BOXES for i in range(12)})
    out = estimate_poses(frames(10), rec.detector, rec.pose, 4, BOX_EXPANSION)
    assert rec.detector_frames == [0, 4, 8]
    assert [fr.bbox_source for fr in out] == [1, 0, 0, 0, 1, 0, 0, 0, 1, 0]


def test_propagated_boxes_come_from_previous_raw_keypoints():
    rec = Recorder({0: TWO_BOXES})
    out = estimate_poses(frames(4), rec.detector, rec.pose, 4, BOX_EXPANSION)
    for i in (1, 2, 3):
        expected = box_from_keypoints(rec.pose_outputs[i - 1], BOX_EXPANSION)
        np.testing.assert_array_equal(rec.pose_calls[i][1], expected)
        np.testing.assert_array_equal(out[i].boxes, expected)
    # the raw keypoint with score 0 sits off the box: leaving it out would give another box
    without_low = np.delete(rec.pose_outputs[0], fakes.LOW_SCORE_KEYPOINT, axis=1)
    assert not np.array_equal(box_from_keypoints(without_low, BOX_EXPANSION), rec.pose_calls[1][1])


def test_slots_keep_detector_order():
    rec = Recorder({0: TWO_BOXES[::-1]})
    out = estimate_poses(frames(1), rec.detector, rec.pose, 1, BOX_EXPANSION)
    np.testing.assert_array_equal(out[0].boxes, np.array(TWO_BOXES[::-1], dtype=np.float32))


def test_pose_model_never_called_without_boxes():
    # detections on frames 0 and 4 only; frames 2-3 and 5 have no box (detector or propagated)
    rec = Recorder({0: TWO_BOXES, 3: TWO_BOXES})
    out = estimate_poses(frames(6), rec.detector, rec.pose, 2, BOX_EXPANSION)
    assert rec.detector_frames == [0, 2, 4]
    assert [i for i, _ in rec.pose_calls] == [0, 1]
    assert [len(fr.boxes) for fr in out] == [2, 2, 0, 0, 0, 0]


def test_detector_returning_flat_empty_array():
    out = estimate_poses(frames(2), lambda f: np.array([]), Recorder({}).pose, 1, BOX_EXPANSION)
    assert [len(fr.boxes) for fr in out] == [0, 0]


def test_pose_model_returning_wrong_count_raises():
    with pytest.raises(ValueError, match="returned 1 poses for 2 boxes"):
        estimate_poses(frames(1), lambda f: np.array(TWO_BOXES, float),
                       lambda f, b: (np.zeros((1, 3, 2)), np.zeros((1, 3))), 1, BOX_EXPANSION)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_bad_detection_interval(bad):
    with pytest.raises(ValueError, match="detection_interval"):
        estimate_poses(frames(1), None, None, bad, BOX_EXPANSION)


def test_pad_detections_bbox_source_and_n_detections():
    rec = Recorder({0: TWO_BOXES, 3: TWO_BOXES[:1]})
    out = estimate_poses(frames(5), rec.detector, rec.pose, 3, BOX_EXPANSION)
    a = pad_detections(out, fakes.K)
    np.testing.assert_array_equal(a["n_detections"], [2, 2, 2, 1, 1])
    np.testing.assert_array_equal(a["bbox_source"], [[1, 1], [0, 0], [0, 0], [1, -1], [0, -1]])
    assert np.all(np.isnan(a["keypoints"][3, 1])) and np.all(np.isnan(a["bboxes"][4, 1]))
    assert np.all(np.isnan(a["bbox_scores"]))
    assert a["keypoints"].dtype == np.float32 and a["bbox_source"].dtype == np.int8


def test_pad_detections_no_detection_at_all():
    out = estimate_poses(frames(3), Recorder({}).detector, None, 1, BOX_EXPANSION)
    a = pad_detections(out, 26)
    assert a["keypoints"].shape == (3, 0, 26, 2)
    np.testing.assert_array_equal(a["n_detections"], [0, 0, 0])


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

def test_parameters_defaults_and_user_values():
    p = s4_parameters({"detection_interval": 4})
    assert p["detection_interval"] == {"value": 4, "source": "user"}
    assert p["pose_model"]["source"] == "default"


@pytest.mark.parametrize("config, match", [
    ({"detection_interval": 0}, "detection_interval"),
    ({"tracking": True}, "unknown keys"),
    ({"pose_model": ""}, "pose_model"),
])
def test_parameters_rejected(config, match):
    with pytest.raises(ValueError, match=match):
        s4_parameters(config)


SOFTWARE = {"go2kin_core": "0.1.0.dev0", "git_commit": "abc", "git_dirty": False,
            "python": "3.11.9", "numpy": "2.4.6", "h5py": "3.16.0", "av": "18.1.1",
            "rtmlib": "0.0.16", "onnxruntime": "1.20.1", "opencv": "4.10.0",
            "onnxruntime_distributions": {"onnxruntime-gpu": "1.20.1"},
            "opencv_distributions": {"opencv-python": "4.10.0.84", "opencv-contrib-python": "4.11.0.86"}}


def test_fingerprint_ignores_recorded_only_libraries_and_parameter_source():
    p = s4_parameters({})
    base = s4_fingerprint({"cam01": "a" * 64}, p, {"detector": "1" * 64}, SOFTWARE)
    other = dict(SOFTWARE, python="3.12.0", numpy="1.26.0", h5py="3.0.0",
                 go2kin_core="9", git_commit="def", git_dirty=True,
                 onnxruntime_distributions={"onnxruntime": "1.20.1"}, opencv_distributions={})
    assert s4_fingerprint({"cam01": "a" * 64}, p, {"detector": "1" * 64}, other) == base
    user = {k: dict(v, source="user") for k, v in p.items()}
    assert s4_fingerprint({"cam01": "a" * 64}, user, {"detector": "1" * 64}, SOFTWARE) == base
    changed = dict(SOFTWARE, opencv="5.1.0")
    assert s4_fingerprint({"cam01": "a" * 64}, p, {"detector": "1" * 64}, changed) != base


# --- the whole stage, with fakes in spawned workers -----------------------------------------------

def make_videos(tiny_video, tmp_path, n_frames=(9, 7)):
    return {f"cam{i + 1:02d}": tiny_video(tmp_path / "videos" / f"trial_cam{i + 1:02d}.mp4", n_frames=n)
            for i, n in enumerate(n_frames)}


def test_run_s4_round_trip_with_fakes(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path)
    out_dir = tmp_path / "run"
    record = _run_s4(videos, out_dir, {"detection_interval": 2}, "cpu", None, None,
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
    # frame 1 propagated from frame 0's raw keypoints, including the invented low-score location
    raw0, _ = fakes.fake_pose(None, cam.bboxes[0].astype(np.float64))
    np.testing.assert_allclose(cam.bboxes[1], box_from_keypoints(raw0, BOX_EXPANSION), rtol=1e-6)

    back = read_run_record(out_dir / "records" / "s4.json")
    assert back == record and back.status == "completed" and back.stage == "S4"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}", back.run_id)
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
    assert qa["keypoints_nan_low_score"] == 10           # one per detection
    assert qa["mean_keypoint_score"] == pytest.approx(0.6)
    assert back.qa["cam02"]["frames"] == 7
    assert sorted(p.name for p in out_dir.iterdir()) == ["pose2d.h5", "records"]


def test_run_s4_uses_given_video_hashes(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(3,))
    record = _run_s4(videos, tmp_path / "run", None, "cpu", 1, {"cam01": "f" * 64},
                     resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert record.inputs["videos"]["cam01"]["sha256"] == "f" * 64
    assert read_pose2d(tmp_path / "run" / "pose2d.h5").cameras["cam01"].video_sha256 == "f" * 64


def test_failing_camera_gives_failed_record_and_no_output(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(4,))
    broken = tmp_path / "videos" / "trial_cam02.mp4"
    broken.write_bytes(b"this is not a video")
    videos["cam02"] = broken
    out_dir = tmp_path / "run"
    with pytest.raises(RuntimeError, match=r"S4 failed for \['cam02'\]"):
        _run_s4(videos, out_dir, None, "cpu", None, None, resolve=fakes.fake_resolve, build=fakes.fake_build)
    assert not (out_dir / "pose2d.h5").exists()
    record = read_run_record(out_dir / "records" / "s4.json")
    assert record.status == "failed" and record.outputs == {}
    assert len(record.warnings) == 1 and record.warnings[0].startswith("cam02: ")


def test_failing_detector_gives_failed_record(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(3,))
    with pytest.raises(RuntimeError, match="detector exploded"):
        _run_s4(videos, tmp_path / "run", None, "cpu", 1, None,
                resolve=fakes.fake_resolve, build=fakes.fake_build_failing_detector)
    data = json.loads((tmp_path / "run" / "records" / "s4.json").read_text(encoding="utf-8"))
    assert data["status"] == "failed" and "detector exploded" in data["warnings"][0]
    assert not (tmp_path / "run" / "pose2d.h5").exists()


def test_output_dir_must_be_empty(tiny_video, tmp_path):
    videos = make_videos(tiny_video, tmp_path, n_frames=(2,))
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "old.txt").write_text("x")
    with pytest.raises(ValueError, match="not an empty folder"):
        _run_s4(videos, tmp_path / "run", None, "cpu", 1, None, resolve=fakes.fake_resolve, build=fakes.fake_build)


def test_run_s4_public_signature():
    import inspect

    params = inspect.signature(s4_pose2d.run_s4).parameters
    assert list(params) == ["videos", "output_dir", "config", "device", "workers", "video_hashes"]
    assert params["device"].default == "cuda" and params["workers"].default is None


def test_gpu_info_on_cpu_is_null():
    assert s4_pose2d.gpu_info("cpu") == (None, None)
