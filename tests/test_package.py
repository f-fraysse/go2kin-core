import go2kin_core


def test_version():
    assert go2kin_core.__version__ == "0.1.0.dev0"


def test_tiny_video_fixture(tiny_video, tmp_path):
    path = tiny_video(tmp_path / "v.mp4", n_frames=3)
    assert path.stat().st_size > 0
