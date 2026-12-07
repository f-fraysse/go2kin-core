import h5py
import numpy as np
import pytest

from go2kin_core.formats.pose2d_formats import (
    COORDINATES,
    KIND,
    Pose2d,
    Pose2dCamera,
    read_pose2d,
    write_pose2d,
)

K = 3
NAMES = ["nose", "left_eye", "right_eye"]
SHA = "ab" * 32


def make_camera(n_detections, D, seed=0, video_file="trial_cam01.mp4"):
    """Synthetic camera: random values in filled slots, NaN / -1 in empty ones."""
    rng = np.random.default_rng(seed)
    n = np.asarray(n_detections, dtype=np.int32)
    F = n.shape[0]
    keypoints = np.full((F, D, K, 2), np.nan, dtype=np.float32)
    scores = np.full((F, D, K), np.nan, dtype=np.float32)
    bboxes = np.full((F, D, 4), np.nan, dtype=np.float32)
    bbox_scores = np.full((F, D), np.nan, dtype=np.float32)
    bbox_source = np.full((F, D), -1, dtype=np.int8)
    for f in range(F):
        m = n[f]
        keypoints[f, :m] = rng.uniform(-50, 2000, size=(m, K, 2))
        scores[f, :m] = rng.uniform(0.01, 1.5, size=(m, K))
        bboxes[f, :m] = rng.uniform(0, 1000, size=(m, 4))
        bbox_source[f, :m] = f % 2
    return Pose2dCamera(n_detections=n, keypoints=keypoints, keypoint_scores=scores, bboxes=bboxes,
                        bbox_scores=bbox_scores, bbox_source=bbox_source, image_size=(1920, 1080),
                        fps=100.0, video_sha256=SHA, video_file=video_file)


def make_pose2d():
    return Pose2d(keypoint_set="TEST_3", keypoint_names=list(NAMES), cameras={
        "cam01": make_camera([2, 0, 1, 2, 1], D=2, seed=1),
        "cam02": make_camera([0, 0, 0], D=0, video_file="trial_cam02.mp4"),     # D = 0
        "cam03": make_camera([0, 0, 0, 0], D=3, video_file="trial_cam03.mp4"),  # all empty, D > 0
    })


def assert_cameras_equal(a, b):
    for name in ("n_detections", "keypoints", "keypoint_scores", "bboxes", "bbox_scores", "bbox_source"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape, name
        np.testing.assert_array_equal(x, y, err_msg=name)
    assert tuple(a.image_size) == tuple(b.image_size)
    assert a.fps == b.fps and a.video_sha256 == b.video_sha256 and a.video_file == b.video_file


@pytest.fixture
def written(tmp_path):
    path = tmp_path / "pose2d.h5"
    write_pose2d(path, make_pose2d())
    return path


def test_round_trip(written, tmp_path):
    original = make_pose2d()
    back = read_pose2d(written)
    assert back.keypoint_set == "TEST_3" and back.keypoint_names == NAMES
    assert list(back.cameras) == ["cam01", "cam02", "cam03"]
    for cam_id in original.cameras:
        assert_cameras_equal(original.cameras[cam_id], back.cameras[cam_id])
    assert back.cameras["cam02"].keypoints.shape == (3, 0, K, 2)
    assert back.cameras["cam01"].n_frames == 5
    assert [p.name for p in tmp_path.iterdir()] == ["pose2d.h5"]  # no temporary file left


def test_attributes_and_storage(written):
    with h5py.File(written, "r") as f:
        assert f.attrs["kind"] == KIND and f.attrs["schema_version"] == "0.1"
        assert f.attrs["coordinates"] == COORDINATES
        assert list(f.attrs["cameras"]) == ["cam01", "cam02", "cam03"]
        g = f["cam01"]
        assert list(g.attrs["image_size"]) == [1920, 1080]
        assert g.attrs["n_frames"] == 5 and g.attrs["video_file"] == "trial_cam01.mp4"
        assert g["keypoints"].chunks == (5, 2, K, 2)
        assert g["keypoints"].compression == "gzip" and g["keypoints"].compression_opts == 4
        assert f["cam02/keypoints"].chunks is None  # zero-size: contiguous


def test_chunks_are_256_frames(tmp_path):
    pose = Pose2d("TEST_3", list(NAMES), {"cam01": make_camera([1] * 600, D=1)})
    write_pose2d(tmp_path / "p.h5", pose)
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert f["cam01/keypoints"].chunks == (256, 1, K, 2)
        assert f["cam01/n_detections"].chunks == (256,)


def test_low_score_keypoints_nan_round_trip(tmp_path):
    cam = make_camera([1, 1], D=1)
    cam.keypoint_scores[0, 0, 1] = 0.0
    cam.keypoint_scores[1, 0, 2] = -0.2
    cam.keypoints[0, 0, 1] = np.nan
    cam.keypoints[1, 0, 2] = np.nan
    write_pose2d(tmp_path / "p.h5", Pose2d("TEST_3", list(NAMES), {"cam01": cam}))
    back = read_pose2d(tmp_path / "p.h5").cameras["cam01"]
    assert np.all(np.isnan(back.keypoints[0, 0, 1])) and back.keypoint_scores[0, 0, 1] == 0.0
    assert back.keypoint_scores[1, 0, 2] == np.float32(-0.2)


def test_writer_rejects_coordinates_with_low_score(tmp_path):
    cam = make_camera([1], D=1)
    cam.keypoint_scores[0, 0, 1] = 0.0  # coordinates left finite
    with pytest.raises(ValueError, match=r"cam01/keypoints: frame 0, slot 0, keypoint 1: score"):
        write_pose2d(tmp_path / "p.h5", Pose2d("TEST_3", list(NAMES), {"cam01": cam}))
    assert not (tmp_path / "p.h5").exists()


def test_writer_rejects_wrong_dtype(tmp_path):
    cam = make_camera([1], D=1)
    cam.keypoints = cam.keypoints.astype(np.float64)
    with pytest.raises(ValueError, match="cam01/keypoints: expected dtype float32"):
        write_pose2d(tmp_path / "p.h5", Pose2d("TEST_3", list(NAMES), {"cam01": cam}))


# --- reader checks: one test each, on a valid file modified in place --------------------------

def modify(path, fn):
    with h5py.File(path, "r+") as f:
        fn(f)


def replace(f, name, data):
    del f[name]
    f.create_dataset(name, data=data)


def expect_error(path, pattern):
    with pytest.raises(ValueError, match=pattern) as info:
        read_pose2d(path)
    assert str(path) in str(info.value)


def test_reader_rejects_wrong_kind(written):
    modify(written, lambda f: f.attrs.__setitem__("kind", "go2kin.pose3d"))
    expect_error(written, "kind: expected 'go2kin.pose2d'")


def test_reader_rejects_unknown_schema_version(written):
    modify(written, lambda f: f.attrs.__setitem__("schema_version", "9.9"))
    expect_error(written, "schema_version: unknown version")


def test_reader_rejects_missing_root_attribute(written):
    modify(written, lambda f: f.attrs.__delitem__("keypoint_names"))
    expect_error(written, "keypoint_names: missing root attribute")


def test_reader_rejects_wrong_coordinates(written):
    modify(written, lambda f: f.attrs.__setitem__("coordinates", "normalised"))
    expect_error(written, "coordinates: expected")


def test_reader_rejects_cameras_not_matching_groups(written):
    modify(written, lambda f: f.attrs.__setitem__("cameras", ["cam01", "cam02"]))
    expect_error(written, "cameras: attribute lists")


def test_reader_rejects_bad_camera_id(written):
    def fn(f):
        f.move("cam03", "camera3")
        f.attrs["cameras"] = ["cam01", "cam02", "camera3"]
    modify(written, fn)
    expect_error(written, r"cameras: camera ID 'camera3'")


def test_reader_rejects_missing_camera_attribute(written):
    modify(written, lambda f: f["cam01"].attrs.__delitem__("fps"))
    expect_error(written, "cam01/fps: missing camera attribute")


def test_reader_rejects_bad_video_sha256(written):
    modify(written, lambda f: f["cam01"].attrs.__setitem__("video_sha256", "xyz"))
    expect_error(written, "cam01/video_sha256")


def test_reader_rejects_video_file_with_folder(written):
    modify(written, lambda f: f["cam01"].attrs.__setitem__("video_file", "videos/trial_cam01.mp4"))
    expect_error(written, "cam01/video_file: expected a file name without folder")


def test_reader_rejects_n_frames_mismatch(written):
    modify(written, lambda f: f["cam01"].attrs.__setitem__("n_frames", 6))
    expect_error(written, "cam01/n_frames: attribute is 6")


def test_reader_rejects_missing_dataset(written):
    modify(written, lambda f: f.__delitem__("cam01/bbox_scores"))
    expect_error(written, "cam01/bbox_scores: missing dataset")


def test_reader_rejects_unknown_dataset(written):
    modify(written, lambda f: f.create_dataset("cam01/track_ids", data=np.zeros(5)))
    expect_error(written, "cam01/track_ids: unknown dataset")


def test_reader_rejects_wrong_dtype(written):
    modify(written, lambda f: replace(f, "cam01/bbox_source", f["cam01/bbox_source"][()].astype(np.int32)))
    expect_error(written, "cam01/bbox_source: expected dtype int8")


def test_reader_rejects_wrong_shape(written):
    modify(written, lambda f: replace(f, "cam01/bboxes", np.full((5, 2, 5), np.nan, dtype=np.float32)))
    expect_error(written, r"cam01/bboxes: expected shape \(5, 2, 4\)")


def test_reader_rejects_wrong_keypoint_count(written):
    modify(written, lambda f: f.attrs.__setitem__("keypoint_names", ["a", "b"]))
    expect_error(written, r"cam01/keypoints: expected shape \(5, 2, 2, 2\)")


def test_reader_rejects_n_detections_above_D(written):
    modify(written, lambda f: replace(f, "cam01/n_detections", np.array([3, 0, 1, 2, 1], dtype=np.int32)))
    expect_error(written, r"cam01/n_detections: frame 0: 3 is outside 0 .. D=2")


def test_reader_rejects_negative_n_detections(written):
    modify(written, lambda f: replace(f, "cam01/n_detections", np.array([2, -1, 1, 2, 1], dtype=np.int32)))
    expect_error(written, r"cam01/n_detections: frame 1: -1 is outside")


def test_reader_rejects_empty_slot_not_nan(written):
    def fn(f):
        kp = f["cam01/keypoints"][()]
        kp[2, 1, 0] = 5.0  # frame 2 has one detection: slot 1 is empty
        replace(f, "cam01/keypoints", kp)
    modify(written, fn)
    expect_error(written, r"cam01/keypoints: frame 2, slot 1: empty slot \(n_detections=1\) is not NaN")


def test_reader_rejects_empty_slot_score_not_nan(written):
    def fn(f):
        s = f["cam03/keypoint_scores"][()]
        s[0, 0, 0] = 0.5
        replace(f, "cam03/keypoint_scores", s)
    modify(written, fn)
    expect_error(written, "cam03/keypoint_scores: frame 0, slot 0: empty slot")


def test_reader_rejects_empty_slot_bbox_source_not_minus_one(written):
    def fn(f):
        s = f["cam01/bbox_source"][()]
        s[1, 0] = 0  # frame 1 has no detection
        replace(f, "cam01/bbox_source", s)
    modify(written, fn)
    expect_error(written, r"cam01/bbox_source: frame 1, slot 0: empty slot is 0, not -1")


def test_reader_rejects_filled_slot_bad_bbox_source(written):
    def fn(f):
        s = f["cam01/bbox_source"][()]
        s[0, 0] = 2
        replace(f, "cam01/bbox_source", s)
    modify(written, fn)
    expect_error(written, r"cam01/bbox_source: frame 0, slot 0: filled slot is 2, not 0 or 1")


def test_reader_rejects_coordinates_with_low_score(written):
    def fn(f):
        s = f["cam01/keypoint_scores"][()]
        s[3, 1, 2] = -0.1  # coordinates stay finite
        replace(f, "cam01/keypoint_scores", s)
    modify(written, fn)
    expect_error(written, r"cam01/keypoints: frame 3, slot 1, keypoint 2: score")
