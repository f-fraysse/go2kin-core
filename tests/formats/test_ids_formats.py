import h5py
import numpy as np
import pytest

from go2kin_core.formats.ids_formats import Ids, read_ids, validate_ids, write_ids

CAMERAS = ["cam01", "cam02", "cam03"]


def valid_ids():
    """Five common frames, two persons, three cameras, D = 3.

    cam01 starts one frame late (shift -1: no frame at common frame 0); cam03 ends one frame early.
    Person 0 is seen in 5 frames, person 1 in 2; cam02 has a duplicate in frame 1.
    """
    F, P, C, D = 5, 2, 3, 3
    camera_frame = np.array([[-1, 0, 4], [0, 1, 5], [1, 2, 6], [2, 3, 7], [3, 4, -1]], dtype=np.int32)
    ids = np.full((F, P, C), -1, dtype=np.int32)
    ids[0, 0] = [-1, 0, 1]
    ids[1, 0] = [0, 0, 0]
    ids[2, 0] = [1, 0, 0]
    ids[3, 0] = [0, 1, -1]
    ids[4, 0] = [0, 0, -1]
    ids[1, 1] = [1, 2, 1]
    ids[2, 1] = [0, -1, 1]
    duplicate_of = np.full((F, C, D), -1, dtype=np.int32)
    duplicate_of[1, 1, 1] = 0                                     # cam02 detection 1 is a duplicate of 0
    seen = np.any(ids >= 0, axis=2)
    n_pairs = np.where(seen, np.array([[3, 1]]).repeat(F, axis=0), 0).astype(np.int32)
    pair_cost = np.where(seen, 0.004, np.nan).astype(np.float32)
    return Ids(cameras=list(CAMERAS), fps=50.0, camera_frame=camera_frame, ids=ids, duplicate_of=duplicate_of,
               n_pairs=n_pairs, pair_cost=pair_cost)


def assert_same(a, b):
    assert a.cameras == b.cameras and a.fps == b.fps
    for name in ("camera_frame", "ids", "duplicate_of", "n_pairs", "pair_cost"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert getattr(a, name).dtype == getattr(b, name).dtype


def test_write_then_read_gives_the_same_arrays(tmp_path):
    ids = valid_ids()
    write_ids(tmp_path / "ids.h5", ids)
    back = read_ids(tmp_path / "ids.h5")
    assert_same(ids, back)
    assert back.n_frames == 5 and back.n_persons == 2
    with h5py.File(tmp_path / "ids.h5", "r") as f:
        assert f.attrs["kind"] == "go2kin.ids" and f.attrs["schema_version"] == "0.1"


def test_no_person_and_no_detection_are_valid(tmp_path):
    F, C = 4, 2
    empty = Ids(cameras=["cam01", "cam02"], fps=100.0,
                camera_frame=np.arange(F * C, dtype=np.int32).reshape(C, F).T.copy(),
                ids=np.zeros((F, 0, C), dtype=np.int32), duplicate_of=np.zeros((F, C, 0), dtype=np.int32),
                n_pairs=np.zeros((F, 0), dtype=np.int32), pair_cost=np.zeros((F, 0), dtype=np.float32))
    write_ids(tmp_path / "ids.h5", empty)
    assert_same(empty, read_ids(tmp_path / "ids.h5"))


def _break(ids, rule):
    """Break one rule of the format in a valid Ids, in place."""
    if rule == "camera_frame below -1":
        ids.camera_frame[2, 1] = -2
    elif rule == "camera_frame does not increase by 1":
        ids.camera_frame[3, 1] = 4
    elif rule == "ids where the camera has no frame":
        ids.ids[0, 1, 0] = 0
        ids.n_pairs[0, 1], ids.pair_cost[0, 1] = 1, 0.004
    elif rule == "duplicate where the camera has no frame":
        ids.duplicate_of[4, 2, 1] = 0
    elif rule == "detection for two persons":
        ids.ids[1, 1, 0] = 0
    elif rule == "detection index beyond D":
        ids.ids[3, 0, 1] = 3
    elif rule == "marked detection in ids":
        ids.duplicate_of[1, 1, 2] = 0                              # person 1 uses cam02 detection 2
    elif rule == "duplicate of a marked detection":
        ids.duplicate_of[1, 1, 2] = 1
        ids.ids[1, 1, 1] = -1
    elif rule == "n_pairs not 0 where not seen":
        ids.n_pairs[4, 1] = 1
    elif rule == "n_pairs 0 where seen":
        ids.n_pairs[0, 0] = 0
    elif rule == "pair_cost not NaN where not seen":
        ids.pair_cost[4, 1] = 0.01
    elif rule == "pair_cost NaN where seen":
        ids.pair_cost[0, 0] = np.nan
    elif rule == "persons not ordered by frames seen":
        ids.ids[:, [0, 1]] = ids.ids[:, [1, 0]]
        ids.n_pairs[:, [0, 1]] = ids.n_pairs[:, [1, 0]]
        ids.pair_cost[:, [0, 1]] = ids.pair_cost[:, [1, 0]]
    elif rule == "wrong dtype":
        ids.pair_cost = ids.pair_cost.astype(np.float64)
    elif rule == "wrong shape":
        ids.n_pairs = ids.n_pairs[:, :1]
    elif rule == "bad camera ID":
        ids.cameras[2] = "camera3"
    elif rule == "bad fps":
        ids.fps = 0.0
    return ids


RULES = ["camera_frame below -1", "camera_frame does not increase by 1", "ids where the camera has no frame",
         "duplicate where the camera has no frame", "detection for two persons", "detection index beyond D",
         "marked detection in ids", "duplicate of a marked detection", "n_pairs not 0 where not seen",
         "n_pairs 0 where seen", "pair_cost not NaN where not seen", "pair_cost NaN where seen",
         "persons not ordered by frames seen", "wrong dtype", "wrong shape", "bad camera ID", "bad fps"]


@pytest.mark.parametrize("rule", RULES)
def test_writer_refuses_a_broken_rule(tmp_path, rule):
    with pytest.raises(ValueError):
        write_ids(tmp_path / "ids.h5", _break(valid_ids(), rule))
    assert list(tmp_path.iterdir()) == []                         # nothing written, no temporary file left


def write_raw(path, ids):
    """Write an Ids with h5py only, bypassing the checks (to test the reader)."""
    with h5py.File(path, "w") as f:
        f.attrs["kind"] = "go2kin.ids"
        f.attrs["schema_version"] = "0.1"
        f.attrs["cameras"] = list(ids.cameras)
        f.attrs["fps"] = float(ids.fps)
        for name in ("camera_frame", "ids", "duplicate_of", "n_pairs", "pair_cost"):
            f.create_dataset(name, data=getattr(ids, name))


@pytest.mark.parametrize("rule", RULES)
def test_reader_refuses_a_broken_rule(tmp_path, rule):
    ids = _break(valid_ids(), rule)
    with pytest.raises(ValueError):
        validate_ids(ids)
    write_raw(tmp_path / "ids.h5", ids)
    with pytest.raises(ValueError, match=str(tmp_path / "ids.h5").replace("\\", "\\\\")):
        read_ids(tmp_path / "ids.h5")


def test_reader_refuses_wrong_kind_and_extra_dataset(tmp_path):
    write_raw(tmp_path / "ids.h5", valid_ids())
    with h5py.File(tmp_path / "ids.h5", "a") as f:
        f.create_dataset("extra", data=np.zeros(3))
    with pytest.raises(ValueError, match="unknown dataset"):
        read_ids(tmp_path / "ids.h5")
    write_raw(tmp_path / "other.h5", valid_ids())
    with h5py.File(tmp_path / "other.h5", "a") as f:
        f.attrs["kind"] = "go2kin.pose2d"
    with pytest.raises(ValueError, match="kind"):
        read_ids(tmp_path / "other.h5")
