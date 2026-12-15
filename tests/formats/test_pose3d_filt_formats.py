import h5py
import numpy as np
import pytest

from go2kin_core.formats.pose3d_filt_formats import (
    Pose3dFilt,
    read_pose3d_filt,
    validate_pose3d_filt,
    write_pose3d_filt,
)

NAMES = ["nose", "left_wrist", "right_wrist", "left_ankle"]


def valid_pose3d_filt():
    """Three frames, two persons, four keypoints.

    Person 0: measured everywhere, except frame 1 keypoint 2 (interpolated) and frame 2 keypoint 3
    (missing). Person 1: missing in frame 0, measured in frames 1 and 2.
    """
    F, P, K = 3, 2, 4
    points = np.full((F, P, K, 3), np.nan, dtype=np.float32)
    state = np.zeros((F, P, K), dtype=np.uint8)
    points[:, 0] = [0.1, 0.2, 1.0]
    state[:, 0] = 1
    state[1, 0, 2] = 2
    points[2, 0, 3], state[2, 0, 3] = np.nan, 0
    points[1:, 1] = [1.0, -0.5, 0.9]
    state[1:, 1] = 1
    return Pose3dFilt(keypoint_names=list(NAMES), fps=100.0, points=points, state=state)


def assert_same(a, b):
    assert a.keypoint_names == b.keypoint_names and a.fps == b.fps
    for name in ("points", "state"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert getattr(a, name).dtype == getattr(b, name).dtype


def test_write_then_read_gives_the_same_arrays(tmp_path):
    pose3d_filt = valid_pose3d_filt()
    write_pose3d_filt(tmp_path / "pose3d_filt.h5", pose3d_filt)
    back = read_pose3d_filt(tmp_path / "pose3d_filt.h5")
    assert_same(pose3d_filt, back)
    assert back.n_frames == 3 and back.n_persons == 2
    with h5py.File(tmp_path / "pose3d_filt.h5", "r") as f:
        assert f.attrs["kind"] == "go2kin.pose3d_filt" and f.attrs["schema_version"] == "0.1"
        assert set(f.keys()) == {"points", "state"} and "cameras" not in f.attrs


def test_no_person_is_valid(tmp_path):
    empty = Pose3dFilt(keypoint_names=["a", "b", "c"], fps=50.0, points=np.zeros((4, 0, 3, 3), dtype=np.float32),
                       state=np.zeros((4, 0, 3), dtype=np.uint8))
    write_pose3d_filt(tmp_path / "pose3d_filt.h5", empty)
    assert_same(empty, read_pose3d_filt(tmp_path / "pose3d_filt.h5"))


def _break(pose3d_filt, rule):
    """Break one rule of the format in a valid Pose3dFilt, in place."""
    if rule == "state not 0, 1 or 2":
        pose3d_filt.state[0, 0, 1] = 3
    elif rule == "point partly NaN":
        pose3d_filt.points[1, 1, 0, 2] = np.nan
    elif rule == "point NaN where measured":
        pose3d_filt.points[0, 0, 0] = np.nan
    elif rule == "point NaN where interpolated":
        pose3d_filt.points[1, 0, 2] = np.nan
    elif rule == "point infinite where measured":
        pose3d_filt.points[2, 1, 1, 0] = np.inf
    elif rule == "point finite where missing":
        pose3d_filt.points[0, 1, 2] = [0.0, 0.0, 0.0]
    elif rule == "point partly finite where missing":
        pose3d_filt.points[2, 0, 3, 1] = 0.5
    elif rule == "state 0 where the point is finite":
        pose3d_filt.state[1, 1, 3] = 0
    elif rule == "wrong dtype":
        pose3d_filt.state = pose3d_filt.state.astype(np.int32)
    elif rule == "wrong points dtype":
        pose3d_filt.points = pose3d_filt.points.astype(np.float64)
    elif rule == "wrong shape":
        pose3d_filt.state = np.ascontiguousarray(pose3d_filt.state.transpose(1, 0, 2))   # (P, F, K)
    elif rule == "duplicate keypoint name":
        pose3d_filt.keypoint_names[3] = "nose"
    elif rule == "bad fps":
        pose3d_filt.fps = 0.0
    return pose3d_filt


RULES = {
    "state not 0, 1 or 2": "state",
    "point partly NaN": "points",
    "point NaN where measured": "points",
    "point NaN where interpolated": "points",
    "point infinite where measured": "points",
    "point finite where missing": "points",
    "point partly finite where missing": "points",
    "state 0 where the point is finite": "points",
    "wrong dtype": "state",
    "wrong points dtype": "points",
    "wrong shape": "state",
    "duplicate keypoint name": "keypoint_names",
    "bad fps": "fps",
}


@pytest.mark.parametrize("rule", RULES)
def test_writer_refuses_a_broken_rule(tmp_path, rule):
    with pytest.raises(ValueError, match=f": {RULES[rule]}: "):
        write_pose3d_filt(tmp_path / "pose3d_filt.h5", _break(valid_pose3d_filt(), rule))
    assert list(tmp_path.iterdir()) == []                         # nothing written, no temporary file left


def write_raw(path, pose3d_filt):
    """Write a Pose3dFilt with h5py only, bypassing the checks (to test the reader)."""
    with h5py.File(path, "w") as f:
        f.attrs["kind"] = "go2kin.pose3d_filt"
        f.attrs["schema_version"] = "0.1"
        f.attrs["keypoint_names"] = list(pose3d_filt.keypoint_names)
        f.attrs["fps"] = float(pose3d_filt.fps)
        for name in ("points", "state"):
            f.create_dataset(name, data=getattr(pose3d_filt, name))


@pytest.mark.parametrize("rule", RULES)
def test_reader_refuses_a_broken_rule(tmp_path, rule):
    pose3d_filt = _break(valid_pose3d_filt(), rule)
    with pytest.raises(ValueError, match=f": {RULES[rule]}: "):
        validate_pose3d_filt(pose3d_filt)
    write_raw(tmp_path / "pose3d_filt.h5", pose3d_filt)
    path = str(tmp_path / "pose3d_filt.h5").replace("\\", "\\\\")
    with pytest.raises(ValueError, match=f"{path}: {RULES[rule]}: "):
        read_pose3d_filt(tmp_path / "pose3d_filt.h5")


def test_the_error_names_the_entry():
    with pytest.raises(ValueError, match=r"points: frame 1, person 0, keypoint 2: .* its state is 2"):
        validate_pose3d_filt(_break(valid_pose3d_filt(), "point NaN where interpolated"))


def test_reader_refuses_wrong_kind_missing_and_extra_dataset(tmp_path):
    write_raw(tmp_path / "extra.h5", valid_pose3d_filt())
    with h5py.File(tmp_path / "extra.h5", "a") as f:
        f.create_dataset("score", data=np.zeros((3, 2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="score: unknown dataset"):
        read_pose3d_filt(tmp_path / "extra.h5")
    write_raw(tmp_path / "missing.h5", valid_pose3d_filt())
    with h5py.File(tmp_path / "missing.h5", "a") as f:
        del f["state"]
    with pytest.raises(ValueError, match="state: missing dataset"):
        read_pose3d_filt(tmp_path / "missing.h5")
    write_raw(tmp_path / "other.h5", valid_pose3d_filt())
    with h5py.File(tmp_path / "other.h5", "a") as f:
        f.attrs["kind"] = "go2kin.pose3d"
    with pytest.raises(ValueError, match="kind"):
        read_pose3d_filt(tmp_path / "other.h5")
