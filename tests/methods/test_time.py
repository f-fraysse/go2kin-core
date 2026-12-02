from go2kin_core.methods.time import offsets_in_frames


def test_offsets_in_frames_p01_example():
    offsets_s = {"cam01": 0.02, "cam02": 0.0, "cam03": 0.03, "cam04": 0.04}
    fps = {"cam01": 100.0, "cam02": 100.0, "cam03": 100.0, "cam04": 100.0}
    assert offsets_in_frames(offsets_s, fps) == {"cam01": 2, "cam02": 0, "cam03": 3, "cam04": 4}


def test_offsets_in_frames_returns_ints_per_camera_fps():
    shifts = offsets_in_frames({"cam01": 0.1, "cam02": 0.1}, {"cam01": 59.94, "cam02": 30.0})
    assert shifts == {"cam01": 6, "cam02": 3}
    assert all(type(v) is int for v in shifts.values())
