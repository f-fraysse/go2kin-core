import dataclasses

import h5py
import numpy as np
import pytest

from go2kin_core.formats.ik_formats import Ik, read_ik, read_ik_mot, validate_ik, write_ik, write_ik_mot

KEYPOINTS = ["nose", "left_hip", "right_hip", "left_knee"]     # nose: no task
COORDINATES = ["pelvis_tilt", "pelvis_tx", "knee_angle_r", "knee_angle_r_beta"]
KINDS = ["rotation", "translation", "rotation", "coupled"]
BODIES = ["pelvis", "femur_r", "tibia_r"]
F, P, K, C, B = 6, 2, len(KEYPOINTS), len(COORDINATES), len(BODIES)


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def valid_ik():
    """Person 0 solved on frames 0-2 and 4-5 (frame 3 not), every task keypoint used except right_hip on frame 5;
    person 1 has no model (nothing solved)."""
    rng = np.random.default_rng(0)
    solved = np.zeros((F, P), np.uint8)
    solved[[0, 1, 2, 4, 5], 0] = 1
    on = solved == 1
    coordinates = np.full((F, P, C), np.nan, np.float32)
    coordinates[on] = rng.normal(size=(on.sum(), C))
    poses = np.full((F, P, B, 4, 4), np.nan, np.float32)
    for f, p in np.argwhere(on):
        for b in range(B):
            poses[f, p, b] = np.eye(4)
            poses[f, p, b, :3, :3] = rotation_z(0.3 * f + b)
            poses[f, p, b, :3, 3] = rng.normal(size=3)
    model = np.full((F, P, K, 3), np.nan, np.float32)
    model[on] = rng.normal(size=(on.sum(), K, 3))
    model[:, :, 0] = np.nan                                       # nose: no task, never a value
    used = np.zeros((F, P, K), np.uint8)
    used[on] = 1
    used[:, :, 0] = 0
    used[5, 0, 2] = 0                                             # right_hip left out on frame 5 (weight 0, say)
    return Ik(kinematic_binding="halpe26_rlu2023", keypoint_names=list(KEYPOINTS), coordinate_names=list(COORDINATES),
              coordinate_kinds=list(KINDS), body_names=list(BODIES), fps=100.0, solved=solved,
              coordinates=coordinates, segment_poses=poses, model_keypoints=model, keypoint_used=used)


def assert_same(a, b):
    for field in ("kinematic_binding", "keypoint_names", "coordinate_names", "coordinate_kinds", "body_names", "fps"):
        assert getattr(a, field) == getattr(b, field), field
    for name in ("solved", "coordinates", "segment_poses", "model_keypoints", "keypoint_used"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape
        np.testing.assert_array_equal(x, y)


def test_write_then_read_gives_the_same_arrays(tmp_path):
    ik = valid_ik()
    write_ik(tmp_path / "ik.h5", ik)
    assert_same(read_ik(tmp_path / "ik.h5"), ik)
    with h5py.File(tmp_path / "ik.h5", "r") as f:
        assert f.attrs["kind"] == "go2kin.ik" and f.attrs["schema_version"] == "0.1"
        assert f["coordinates"].compression == "gzip"


def test_no_person_is_valid(tmp_path):
    ik = valid_ik()
    empty = dataclasses.replace(ik, **{name: getattr(ik, name)[:, :0] for name in
                                       ("solved", "coordinates", "segment_poses", "model_keypoints", "keypoint_used")})
    write_ik(tmp_path / "ik.h5", empty)
    assert read_ik(tmp_path / "ik.h5").n_persons == 0


def _break(ik, rule):
    ik = dataclasses.replace(ik, **{name: getattr(ik, name).copy() for name in
                                    ("solved", "coordinates", "segment_poses", "model_keypoints", "keypoint_used")})
    if rule == "solved_value":
        ik.solved[3, 0] = 2
        return ik, "solved"
    if rule == "used_value":
        ik.keypoint_used[0, 0, 1] = 3
        return ik, "keypoint_used"
    if rule == "coordinate_nan_where_solved":
        ik.coordinates[0, 0, 1] = np.nan
        return ik, "coordinates"
    if rule == "coordinate_value_where_not_solved":
        ik.coordinates[3, 0, 0] = 0.0
        return ik, "coordinates"
    if rule == "pose_nan_where_solved":
        ik.segment_poses[1, 0, 2, 0, 0] = np.nan
        return ik, "segment_poses"
    if rule == "pose_value_where_not_solved":
        ik.segment_poses[0, 1, 0] = np.eye(4)
        return ik, "segment_poses"
    if rule == "pose_last_row":
        ik.segment_poses[2, 0, 1, 3, 0] = 0.5
        return ik, "segment_poses"
    if rule == "pose_not_orthonormal":
        ik.segment_poses[2, 0, 1, :3, :3] *= 1.01
        return ik, "segment_poses"
    if rule == "keypoint_partly_nan":
        ik.model_keypoints[0, 0, 1, 2] = np.nan
        return ik, "model_keypoints"
    if rule == "keypoint_value_where_not_solved":
        ik.model_keypoints[3, 0, 1] = 0.0
        return ik, "model_keypoints"
    if rule == "keypoint_task_on_some_frames_only":
        ik.model_keypoints[0, 0, 0] = 0.0
        return ik, "model_keypoints"
    if rule == "used_without_value":
        ik.keypoint_used[3, 0, 1] = 1
        return ik, "keypoint_used"
    if rule == "repeated_coordinate":
        return dataclasses.replace(ik, coordinate_names=["pelvis_tilt"] * C), "coordinate_names"
    if rule == "unknown_kind":
        return dataclasses.replace(ik, coordinate_kinds=["rotation", "angle", "rotation", "coupled"]), "coordinate_kinds"
    if rule == "names_do_not_match_sizes":
        return dataclasses.replace(ik, body_names=BODIES[:2]), "segment_poses"
    if rule == "dtype":
        return dataclasses.replace(ik, coordinates=ik.coordinates.astype(np.float64)), "coordinates"
    if rule == "fps":
        return dataclasses.replace(ik, fps=0.0), "fps"
    raise AssertionError(rule)


RULES = ["solved_value", "used_value", "coordinate_nan_where_solved", "coordinate_value_where_not_solved",
         "pose_nan_where_solved", "pose_value_where_not_solved", "pose_last_row", "pose_not_orthonormal",
         "keypoint_partly_nan", "keypoint_value_where_not_solved", "keypoint_task_on_some_frames_only",
         "used_without_value", "repeated_coordinate", "unknown_kind", "names_do_not_match_sizes", "dtype", "fps"]


@pytest.mark.parametrize("rule", RULES)
def test_writer_refuses_a_broken_rule_and_writes_nothing(tmp_path, rule):
    broken, where = _break(valid_ik(), rule)
    with pytest.raises(ValueError, match=rf"ik\.h5: {where}"):
        write_ik(tmp_path / "ik.h5", broken)
    assert list(tmp_path.iterdir()) == []


def write_raw(path, ik):
    """Write without validation, as a file from elsewhere might be."""
    with h5py.File(path, "w") as f:
        f.attrs["kind"] = "go2kin.ik"
        f.attrs["schema_version"] = "0.1"
        f.attrs["fps"] = float(ik.fps)
        f.attrs["kinematic_binding"] = ik.kinematic_binding
        for name in ("keypoint_names", "coordinate_names", "coordinate_kinds", "body_names"):
            f.attrs[name] = list(getattr(ik, name))
        for name in ("solved", "coordinates", "segment_poses", "model_keypoints", "keypoint_used"):
            f.create_dataset(name, data=getattr(ik, name))


@pytest.mark.parametrize("rule", [r for r in RULES if r != "repeated_coordinate"])
def test_reader_refuses_a_broken_rule(tmp_path, rule):
    broken, where = _break(valid_ik(), rule)
    write_raw(tmp_path / "ik.h5", broken)
    with pytest.raises(ValueError, match=rf"ik\.h5: {where}"):
        read_ik(tmp_path / "ik.h5")


def test_the_error_names_the_entry():
    broken, _ = _break(valid_ik(), "pose_last_row")
    with pytest.raises(ValueError, match=r"<Ik>: segment_poses: frame 2, person 0, body femur_r: last row"):
        validate_ik(broken)


def test_reader_refuses_wrong_kind_missing_and_extra_dataset(tmp_path):
    ik = valid_ik()
    for change, match in (("kind", "kind: expected"), ("missing", "keypoint_used: missing dataset"),
                          ("extra", "velocities: unknown dataset")):
        path = tmp_path / f"{change}.h5"
        write_raw(path, ik)
        with h5py.File(path, "a") as f:
            if change == "kind":
                f.attrs["kind"] = "go2kin.pose3d_filt"
            elif change == "missing":
                del f["keypoint_used"]
            else:
                f.create_dataset("velocities", data=np.zeros(1))
        with pytest.raises(ValueError, match=match):
            read_ik(path)


def test_mot_holds_rotations_in_degrees_and_the_rest_as_given(tmp_path):
    times = np.array([0.04, 0.05, 0.07])
    q = np.array([[0.1, 1.5, -0.5, 0.02], [0.2, 1.6, -0.6, 0.03], [7.0, -2.0, 0.0, 0.0]])
    write_ik_mot(tmp_path / "a.mot", times, COORDINATES, KINDS, q)
    text = (tmp_path / "a.mot").read_bytes()
    assert b"\r\n" not in text and text.startswith(b"ik\nversion=1\nnRows=3\nnColumns=5\ninDegrees=yes\nendheader\n")
    t, names, values = read_ik_mot(tmp_path / "a.mot")
    assert names == COORDINATES
    np.testing.assert_allclose(t, times, atol=1e-8)
    expected = q.copy()
    expected[:, [0, 2]] = np.degrees(q[:, [0, 2]])               # rotations only; coupled stays in radians
    np.testing.assert_allclose(values, expected, atol=1e-9)


def test_mot_refuses_shapes_that_do_not_fit_and_nan(tmp_path):
    with pytest.raises(ValueError, match="do not fit"):
        write_ik_mot(tmp_path / "a.mot", [0.0], COORDINATES, KINDS, np.zeros((2, C)))
    with pytest.raises(ValueError, match="finite"):
        write_ik_mot(tmp_path / "a.mot", [0.0], COORDINATES, KINDS, np.full((1, C), np.nan))
    assert list(tmp_path.iterdir()) == []
