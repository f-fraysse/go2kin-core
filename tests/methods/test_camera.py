import numpy as np
import pytest

from go2kin_core.methods import camera
from go2kin_core.methods.camera import (
    ROUND_TRIP_TOLERANCE_PX,
    distort_points,
    focal_length,
    normalised_projection_matrix,
    undistort_points,
)
from tests.methods.synthetic_cameras import FOCAL_PX, IMAGE_SIZE, MILD_DISTORTIONS, intrinsic_matrix

K = intrinsic_matrix()


def image_grid(margin_px):
    """Normalised points of an undistorted grid across the image, extended by margin_px outside it."""
    u = np.linspace(-margin_px, IMAGE_SIZE[0] + margin_px, 25)
    v = np.linspace(-margin_px, IMAGE_SIZE[1] + margin_px, 15)
    uu, vv = np.meshgrid(u, v)
    return np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]], axis=-1)   # (15, 25, 2)


@pytest.mark.parametrize("distortions", list(MILD_DISTORTIONS) + [np.zeros(5)])
def test_undistort_inverts_the_forward_model(distortions):
    normalised = image_grid(margin_px=50.0)                    # across the image and just outside it
    pixels = distort_points(normalised, K, distortions, "brown_conrady")
    back = undistort_points(pixels, K, distortions, "brown_conrady")
    assert back.shape == normalised.shape and back.dtype == np.float64
    np.testing.assert_allclose(back, normalised, rtol=0, atol=1e-9)


def test_point_that_does_not_come_back_is_nan(monkeypatch):
    # Independent of OpenCV's solver: the OpenCV call inside undistort_points (whichever of the
    # two this cv2 has) is replaced by one whose first result is shifted 0.01 normalised units
    # (14 px) away from the true answer. That point does not distort back to its pixel: NaN.
    name = "undistortPointsIter" if hasattr(camera.cv2, "undistortPointsIter") else "undistortPoints"
    solver = getattr(camera.cv2, name)

    def shifted_solver(*args, **kwargs):
        out = solver(*args, **kwargs).copy()                    # (n, 1, 2)
        out[0, 0] += 0.01
        return out

    monkeypatch.setattr(camera.cv2, name, shifted_solver)
    distortions = np.array([-0.1, 0.05, 0.001, -0.001, 0.0])
    pixels = distort_points(np.array([[0.3, 0.2], [0.1, -0.2]]), K, distortions, "brown_conrady")
    out = undistort_points(pixels, K, distortions, "brown_conrady")
    assert np.all(np.isnan(out[0]))
    np.testing.assert_allclose(out[1], [0.1, -0.2], atol=1e-12)


def test_far_point_is_nan_or_comes_back():
    # (2, 2) in normalised coordinates distorts to about (10469, 10071) px. OpenCV 4.11 does not
    # find it again (NaN); OpenCV 4.13+ and 5.x, whose iteration is damped (OpenCV PR #27993),
    # do. Either way, a result that is returned distorts back to its pixel.
    distortions = np.array([-0.1, 0.05, 0.001, -0.001, 0.0])
    far = distort_points(np.array([2.0, 2.0]), K, distortions, "brown_conrady")
    out = undistort_points(far, K, distortions, "brown_conrady")
    if not np.all(np.isnan(out)):
        back = distort_points(out, K, distortions, "brown_conrady")
        assert np.linalg.norm(back - far) <= ROUND_TRIP_TOLERANCE_PX


def test_nan_in_nan_out_and_shape_kept():
    pixels = np.full((2, 3, 2), 500.0)
    pixels[0, 1] = np.nan
    pixels[1, 2, 0] = np.nan
    for model in ("brown_conrady", "pinhole"):
        out = undistort_points(pixels, K, MILD_DISTORTIONS[0] if model == "brown_conrady" else np.zeros(5), model)
        assert out.shape == (2, 3, 2)
        assert np.all(np.isnan(out[0, 1])) and np.all(np.isnan(out[1, 2]))
        assert np.all(np.isfinite(out[0, 0]))


def test_all_nan_input():
    out = undistort_points(np.full((4, 2), np.nan), K, MILD_DISTORTIONS[0], "brown_conrady")
    assert out.shape == (4, 2) and np.all(np.isnan(out))


def test_pinhole_applies_only_the_intrinsic_matrix():
    K2 = np.array([[1000.0, 0.0, 600.0], [0.0, 1200.0, 400.0], [0.0, 0.0, 1.0]])
    pixels = np.array([[600.0, 400.0], [1600.0, 1600.0], [100.0, -200.0]])
    expected = np.array([[0.0, 0.0], [1.0, 1.0], [-0.5, -0.5]])
    np.testing.assert_allclose(undistort_points(pixels, K2, np.zeros(5), "pinhole"), expected, atol=1e-15)
    np.testing.assert_allclose(distort_points(expected, K2, np.zeros(5), "pinhole"), pixels, atol=1e-12)


def test_pinhole_ignores_the_distortions_argument():
    pixels = np.array([[100.0, 200.0]])
    np.testing.assert_array_equal(undistort_points(pixels, K, MILD_DISTORTIONS[0], "pinhole"),
                                  undistort_points(pixels, K, np.zeros(5), "pinhole"))


def test_kannala_brandt_raises():
    with pytest.raises(NotImplementedError, match="kannala_brandt"):
        undistort_points(np.zeros((1, 2)), K, np.zeros(4), "kannala_brandt")
    with pytest.raises(NotImplementedError, match="kannala_brandt"):
        distort_points(np.zeros((1, 2)), K, np.zeros(4), "kannala_brandt")


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown camera model"):
        undistort_points(np.zeros((1, 2)), K, np.zeros(5), "fisheye")


def test_skew_is_refused():
    skewed = K.copy()
    skewed[0, 1] = 2.0
    for call in (lambda: undistort_points(np.zeros((1, 2)), skewed, np.zeros(5), "brown_conrady"),
                 lambda: distort_points(np.zeros((1, 2)), skewed, np.zeros(5), "pinhole"),
                 lambda: focal_length(skewed)):
        with pytest.raises(ValueError, match="no skew"):
            call()


def test_normalised_projection_matrix():
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    P = normalised_projection_matrix(R, np.array([1.0, 2.0, 3.0]))
    assert P.shape == (3, 4) and P.dtype == np.float64
    np.testing.assert_array_equal(P, [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3]])


def test_normalised_distance_times_focal_length_is_pixels():
    a, b = np.array([700.0, 300.0]), np.array([1500.0, 900.0])
    for model, distortions in (("pinhole", np.zeros(5)), ("brown_conrady", np.zeros(5))):
        na, nb = undistort_points(np.stack([a, b]), K, distortions, model)
        assert np.linalg.norm(na - nb) * focal_length(K) == pytest.approx(np.linalg.norm(a - b), rel=1e-12)


def test_focal_length_is_the_mean_of_fx_and_fy():
    assert focal_length(np.array([[1000.0, 0, 5], [0, 1200.0, 5], [0, 0, 1]])) == 1100.0
    assert focal_length(K) == FOCAL_PX
