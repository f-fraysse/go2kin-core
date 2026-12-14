import h5py
import numpy as np
import pytest

from go2kin_core.formats.pose3d_formats import Pose3d, read_pose3d, validate_pose3d, write_pose3d

CAMERAS = ["cam01", "cam02", "cam03"]
NAMES = ["nose", "left_wrist", "right_wrist", "left_ankle"]


def valid_pose3d():
    """Three frames, two persons, three cameras, four keypoints (C != K).

    Person 0: solved everywhere from cameras 0 and 1, camera 2 available and left out, except
    frame 2 keypoint 3, missing with cameras 0 and 1 available. Person 1: not seen in frame 0;
    solved from all three cameras in frames 1 and 2.
    """
    F, P, C, K = 3, 2, 3, 4
    points = np.full((F, P, K, 3), np.nan, dtype=np.float32)
    score = np.full((F, P, K), np.nan, dtype=np.float32)
    state = np.zeros((F, P, C, K), dtype=np.uint8)
    residual = np.full((F, P, C, K), np.nan, dtype=np.float32)
    points[:, 0] = [0.1, 0.2, 1.0]
    score[:, 0] = 0.8
    state[:, 0, :2] = 2
    state[:, 0, 2] = 1
    residual[:, 0, :2] = 0.01
    residual[:, 0, 2] = 0.4
    points[2, 0, 3], score[2, 0, 3] = np.nan, np.nan                 # missing: no set passed
    state[2, 0, :2, 3] = 1
    state[2, 0, 2, 3] = 0
    residual[2, 0, :, 3] = np.nan
    points[1:, 1] = [1.0, -0.5, 0.9]
    score[1:, 1] = 0.9
    state[1:, 1] = 2
    residual[1:, 1] = 0.02
    return Pose3d(cameras=list(CAMERAS), keypoint_names=list(NAMES), fps=100.0, points=points, score=score,
                  camera_state=state, residual=residual)


def assert_same(a, b):
    assert a.cameras == b.cameras and a.keypoint_names == b.keypoint_names and a.fps == b.fps
    for name in ("points", "score", "camera_state", "residual"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert getattr(a, name).dtype == getattr(b, name).dtype


def test_write_then_read_gives_the_same_arrays(tmp_path):
    pose3d = valid_pose3d()
    write_pose3d(tmp_path / "pose3d.h5", pose3d)
    back = read_pose3d(tmp_path / "pose3d.h5")
    assert_same(pose3d, back)
    assert back.n_frames == 3 and back.n_persons == 2
    with h5py.File(tmp_path / "pose3d.h5", "r") as f:
        assert f.attrs["kind"] == "go2kin.pose3d" and f.attrs["schema_version"] == "0.1"


def test_no_person_is_valid(tmp_path):
    F, C, K = 4, 2, 3
    empty = Pose3d(cameras=["cam01", "cam02"], keypoint_names=["a", "b", "c"], fps=50.0,
                   points=np.zeros((F, 0, K, 3), dtype=np.float32), score=np.zeros((F, 0, K), dtype=np.float32),
                   camera_state=np.zeros((F, 0, C, K), dtype=np.uint8),
                   residual=np.zeros((F, 0, C, K), dtype=np.float32))
    write_pose3d(tmp_path / "pose3d.h5", empty)
    assert_same(empty, read_pose3d(tmp_path / "pose3d.h5"))


def test_a_score_above_1_is_accepted(tmp_path):
    pose3d = valid_pose3d()
    pose3d.score[1, 1, 2] = 1.7                         # pose model confidences are not clipped to [0, 1]
    write_pose3d(tmp_path / "pose3d.h5", pose3d)
    assert read_pose3d(tmp_path / "pose3d.h5").score[1, 1, 2] == np.float32(1.7)


def _break(pose3d, rule):
    """Break one rule of the format in a valid Pose3d, in place."""
    if rule == "camera_state not 0, 1 or 2":
        pose3d.camera_state[0, 0, 2, 0] = 3
    elif rule == "point partly NaN":
        pose3d.points[1, 0, 1, 2] = np.nan
    elif rule == "solved point with fewer than 2 cameras used":
        pose3d.camera_state[0, 0, 1, 0] = 1
    elif rule == "missing point with a camera used":
        pose3d.camera_state[2, 0, 0, 3] = 2
    elif rule == "missing point with two cameras used":
        pose3d.camera_state[0, 1, :2, 0] = 2
    elif rule == "score NaN where solved":
        pose3d.score[1, 1, 0] = np.nan
    elif rule == "score finite where missing":
        pose3d.score[0, 1, 0] = 0.5
    elif rule == "score 0 where solved":
        pose3d.score[1, 1, 0] = 0.0
    elif rule == "score negative where solved":
        pose3d.score[1, 1, 0] = -0.2
    elif rule == "score infinite where solved":
        pose3d.score[1, 1, 0] = np.inf
    elif rule == "residual NaN for a used camera":
        pose3d.residual[1, 1, 2, 3] = np.nan
    elif rule == "residual NaN for a camera left out":
        pose3d.residual[0, 0, 2, 1] = np.nan
    elif rule == "residual for a camera not available":
        pose3d.camera_state[0, 0, 2, 1] = 0
    elif rule == "residual where the point is missing":
        pose3d.residual[2, 0, 0, 3] = 0.3
    elif rule == "residual negative":
        pose3d.residual[1, 1, 0, 0] = -0.01
    elif rule == "wrong dtype":
        pose3d.camera_state = pose3d.camera_state.astype(np.int32)
    elif rule == "wrong shape":
        pose3d.residual = np.ascontiguousarray(pose3d.residual.transpose(0, 1, 3, 2))   # (F, P, K, C)
    elif rule == "bad camera ID":
        pose3d.cameras[2] = "camera3"
    elif rule == "duplicate keypoint name":
        pose3d.keypoint_names[3] = "nose"
    elif rule == "bad fps":
        pose3d.fps = float("nan")
    return pose3d


RULES = {
    "camera_state not 0, 1 or 2": "camera_state",
    "point partly NaN": "points",
    "solved point with fewer than 2 cameras used": "camera_state",
    "missing point with a camera used": "camera_state",
    "missing point with two cameras used": "camera_state",
    "score NaN where solved": "score",
    "score finite where missing": "score",
    "score 0 where solved": "score",
    "score negative where solved": "score",
    "score infinite where solved": "score",
    "residual NaN for a used camera": "residual",
    "residual NaN for a camera left out": "residual",
    "residual for a camera not available": "residual",
    "residual where the point is missing": "residual",
    "residual negative": "residual",
    "wrong dtype": "camera_state",
    "wrong shape": "residual",
    "bad camera ID": "cameras",
    "duplicate keypoint name": "keypoint_names",
    "bad fps": "fps",
}


@pytest.mark.parametrize("rule", RULES)
def test_writer_refuses_a_broken_rule(tmp_path, rule):
    with pytest.raises(ValueError, match=f": {RULES[rule]}: "):
        write_pose3d(tmp_path / "pose3d.h5", _break(valid_pose3d(), rule))
    assert list(tmp_path.iterdir()) == []                         # nothing written, no temporary file left


def write_raw(path, pose3d):
    """Write a Pose3d with h5py only, bypassing the checks (to test the reader)."""
    with h5py.File(path, "w") as f:
        f.attrs["kind"] = "go2kin.pose3d"
        f.attrs["schema_version"] = "0.1"
        f.attrs["cameras"] = list(pose3d.cameras)
        f.attrs["keypoint_names"] = list(pose3d.keypoint_names)
        f.attrs["fps"] = float(pose3d.fps)
        for name in ("points", "score", "camera_state", "residual"):
            f.create_dataset(name, data=getattr(pose3d, name))


@pytest.mark.parametrize("rule", RULES)
def test_reader_refuses_a_broken_rule(tmp_path, rule):
    pose3d = _break(valid_pose3d(), rule)
    with pytest.raises(ValueError, match=f": {RULES[rule]}: "):
        validate_pose3d(pose3d)
    write_raw(tmp_path / "pose3d.h5", pose3d)
    path = str(tmp_path / "pose3d.h5").replace("\\", "\\\\")
    with pytest.raises(ValueError, match=f"{path}: {RULES[rule]}: "):
        read_pose3d(tmp_path / "pose3d.h5")


def test_reader_refuses_wrong_kind_missing_and_extra_dataset(tmp_path):
    write_raw(tmp_path / "extra.h5", valid_pose3d())
    with h5py.File(tmp_path / "extra.h5", "a") as f:
        f.create_dataset("camera_frame", data=np.zeros((3, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="camera_frame: unknown dataset"):
        read_pose3d(tmp_path / "extra.h5")
    write_raw(tmp_path / "missing.h5", valid_pose3d())
    with h5py.File(tmp_path / "missing.h5", "a") as f:
        del f["residual"]
    with pytest.raises(ValueError, match="residual: missing dataset"):
        read_pose3d(tmp_path / "missing.h5")
    write_raw(tmp_path / "other.h5", valid_pose3d())
    with h5py.File(tmp_path / "other.h5", "a") as f:
        f.attrs["kind"] = "go2kin.ids"
    with pytest.raises(ValueError, match="kind"):
        read_pose3d(tmp_path / "other.h5")
