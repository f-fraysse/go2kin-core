import copy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from go2kin_core.formats.calibration import (
    calibration_from_dict,
    calibration_to_dict,
    read_calibration,
    rotation_matrix,
    rotation_vector_from_matrix,
    write_calibration,
)

EXAMPLE = {
    "schema_version": "0.1",
    "kind": "go2kin.calibration",
    "convention": "OpenCV: x_cam = R(rotation) @ X_world + translation; rotation is a Rodrigues vector (rad); "
                  "translation in metres; size = [width, height] px",
    "created_by": "go2kin_core.adapters.v1 0.1.0.dev0",
    "created_at": "2026-12-02T10:15:00+10:30",
    "cameras": {
        "cam01": {
            "size": [1920, 1080],
            "model": "brown_conrady",
            "matrix": [[1194.773, 0.0, 968.417], [0.0, 1193.996, 512.944], [0.0, 0.0, 1.0]],
            "distortions": [0.05382, -0.20208, -0.00607, 0.00118, 0.22632],
            "estimated_coefficients": ["k1", "k2", "p1", "p2", "k3"],
            "rotation": [1.6312, -0.9043, 0.8714],
            "translation": [-0.8321, 1.0227, 2.4944],
            "quality": {"intrinsic_rms_px": 0.254, "intrinsic_frames": 30},
            "metadata": {"serial": "C3501326042700", "lens_mode": "linear", "zoom": None,
                         "intrinsics_source": None},
        }
    },
    "extrinsics_quality": {"bundle_rms_px": None, "n_points": None},
    "board": {"type": "charuco", "columns": 5, "rows": 7, "square_size_m": 0.119,
              "marker_ratio": 0.75, "dictionary": "DICT_4X4_50"},
    "provenance": {"converted_from": "go2kin_v1",
                   "source_file": "calibrations/calibration_2026-11-02-15-35.json",
                   "source_sha256": "0" * 64},
}


def example():
    return copy.deepcopy(EXAMPLE)


def cam(d):
    return d["cameras"]["cam01"]


def rejects(d, field):
    with pytest.raises(ValueError, match=field):
        calibration_from_dict(d)


# --- round trips ---

def test_dict_round_trip_is_identical():
    d = example()
    out = calibration_to_dict(calibration_from_dict(d))
    assert out == EXAMPLE
    assert json.dumps(out) == json.dumps(EXAMPLE)  # same key order too


def test_file_round_trip(tmp_path):
    calib = calibration_from_dict(example())
    path = tmp_path / "calibration.json"
    write_calibration(path, calib)
    assert read_calibration(path) == calib
    assert [p.name for p in tmp_path.iterdir()] == ["calibration.json"]  # no temp file left behind


def test_parameters_are_float64():
    camera = calibration_from_dict(example()).cameras["cam01"]
    for arr in (camera.matrix, camera.distortions, camera.rotation, camera.translation):
        assert arr.dtype == np.float64


def test_error_names_the_file(tmp_path):
    d = example()
    cam(d)["size"] = [0, 1080]
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match=r"calibration\.json: cameras\.cam01\.size"):
        read_calibration(path)


# --- header ---

def test_rejects_unknown_kind():
    d = example()
    d["kind"] = "go2kin.sync"
    rejects(d, "kind")


def test_rejects_unknown_schema_version():
    d = example()
    d["schema_version"] = "0.2"
    rejects(d, "schema_version")


def test_rejects_missing_field():
    d = example()
    del d["board"]
    rejects(d, "board: missing")


def test_rejects_missing_camera_field():
    d = example()
    del cam(d)["translation"]
    rejects(d, r"cameras\.cam01\.translation: missing")


def test_rejects_unknown_field():
    d = example()
    d["extra"] = 1
    rejects(d, "extra: unknown")


# --- cameras ---

def test_rejects_bad_camera_id():
    d = example()
    d["cameras"] = {"camera1": cam(d)}
    rejects(d, "camera1")


def test_rejects_three_digit_camera_id():
    d = example()
    d["cameras"] = {"cam001": cam(d)}
    rejects(d, "cam001")


def test_rejects_no_cameras():
    d = example()
    d["cameras"] = {}
    rejects(d, "at least one camera")


@pytest.mark.parametrize("size", [[1920], [1920, 0], [1920.0, 1080], [-1, 1080], "1920x1080", [True, 1080]])
def test_rejects_bad_size(size):
    d = example()
    cam(d)["size"] = size
    rejects(d, "size")


def test_rejects_non_3x3_matrix():
    d = example()
    cam(d)["matrix"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    rejects(d, "matrix")


def test_rejects_matrix_bad_last_row():
    d = example()
    cam(d)["matrix"][2] = [0.0, 0.1, 1.0]
    rejects(d, "last row")


def test_rejects_non_positive_focal_length():
    d = example()
    cam(d)["matrix"][1][1] = -5.0
    rejects(d, "fx and fy")


def test_rejects_wrong_type_in_matrix():
    d = example()
    cam(d)["matrix"][0][0] = "1194"
    rejects(d, r"matrix\[0\]\[0\]")


def test_rejects_unknown_model():
    d = example()
    cam(d)["model"] = "fisheye"
    rejects(d, "model")


def test_rejects_brown_conrady_wrong_distortion_count():
    d = example()
    cam(d)["distortions"] = [0.1, 0.2, 0.0, 0.0]
    rejects(d, "distortions")


def test_rejects_brown_conrady_unknown_coefficient():
    d = example()
    cam(d)["estimated_coefficients"] = ["k1", "k4"]
    rejects(d, "estimated_coefficients")


def test_accepts_brown_conrady_subset_of_coefficients():
    d = example()
    cam(d)["estimated_coefficients"] = ["k1", "k2"]
    calibration_from_dict(d)


def test_accepts_pinhole():
    d = example()
    cam(d).update(model="pinhole", distortions=[0.0] * 5, estimated_coefficients=[])
    assert calibration_to_dict(calibration_from_dict(d)) == d


def test_rejects_pinhole_with_nonzero_distortion():
    d = example()
    cam(d).update(model="pinhole", estimated_coefficients=[])
    rejects(d, "pinhole model requires")


def test_rejects_pinhole_with_coefficients():
    d = example()
    cam(d).update(model="pinhole", distortions=[0.0] * 5, estimated_coefficients=["k1"])
    rejects(d, "estimated_coefficients")


def test_accepts_kannala_brandt():
    d = example()
    cam(d).update(model="kannala_brandt", distortions=[0.1, 0.01, 0.0, 0.0],
                  estimated_coefficients=["k1", "k2", "k3", "k4"])
    calibration_from_dict(d)


def test_rejects_kannala_brandt_five_values():
    d = example()
    cam(d).update(model="kannala_brandt", estimated_coefficients=["k1"])
    rejects(d, "distortions")


def test_rejects_kannala_brandt_tangential_coefficient():
    d = example()
    cam(d).update(model="kannala_brandt", distortions=[0.1, 0.0, 0.0, 0.0], estimated_coefficients=["p1"])
    rejects(d, "estimated_coefficients")


@pytest.mark.parametrize("key", ["rotation", "translation"])
@pytest.mark.parametrize("value", [[1.0, 2.0], [1.0, 2.0, float("nan")], [1.0, 2.0, float("inf")], [1.0, 2.0, None]])
def test_rejects_bad_rotation_and_translation(key, value):
    d = example()
    cam(d)[key] = value
    rejects(d, key)


@pytest.mark.parametrize("key", ["quality", "metadata"])
def test_rejects_non_object_camera_records(key):
    d = example()
    cam(d)[key] = None
    rejects(d, key)


@pytest.mark.parametrize("key", ["extrinsics_quality", "board", "provenance"])
def test_rejects_non_object_records(key):
    d = example()
    d[key] = []
    rejects(d, key)


# --- rotations ---

def test_rotation_round_trip_on_random_rotations():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rotvec = axis * rng.uniform(0.0, 0.95 * np.pi)  # below pi, where the rotation vector is unique
        calib = calibration_from_dict(example())
        camera = calib.cameras["cam01"]
        camera.rotation = rotvec
        R = rotation_matrix(camera)
        np.testing.assert_allclose(rotation_vector_from_matrix(R), rotvec, rtol=0, atol=1e-12)


def test_rotation_matrix_round_trip_on_scipy_random_rotations():
    camera = calibration_from_dict(example()).cameras["cam01"]
    for R in Rotation.random(1000, random_state=1).as_matrix():
        camera.rotation = rotation_vector_from_matrix(R)
        np.testing.assert_allclose(rotation_matrix(camera), R, rtol=0, atol=1e-12)


def test_rotation_matrix_convention():
    camera = calibration_from_dict(example()).cameras["cam01"]
    camera.rotation = np.array([0.0, 0.0, np.pi / 2])  # 90 deg about z
    np.testing.assert_allclose(rotation_matrix(camera) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-15)


@pytest.mark.parametrize("R", [
    np.diag([1.0, 1.0, -1.0]),           # reflection, det = -1
    2.0 * np.eye(3),                     # scaled
    np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),  # shear
    np.eye(2),                           # wrong shape
])
def test_rotation_vector_rejects_non_rotation(R):
    with pytest.raises(ValueError):
        rotation_vector_from_matrix(R)
