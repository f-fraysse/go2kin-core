import hashlib

import pytest

from go2kin_core.formats.hashing import CHUNK_BYTES, sha256_file
from go2kin_core.formats.video import count_frames_exact, read_video_info


def test_sha256_file_matches_hashlib(tmp_path):
    data = bytes(range(256)) * (CHUNK_BYTES // 256 * 3 + 7)  # more than three chunks, not a multiple
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_sha256_empty_file(tmp_path):
    path = tmp_path / "empty"
    path.write_bytes(b"")
    assert sha256_file(path) == hashlib.sha256(b"").hexdigest()


def test_read_video_info(tiny_video, tmp_path):
    path = tiny_video(tmp_path / "tiny.mp4", n_frames=10, width=64, height=48, fps=30)
    info = read_video_info(path)
    assert info == {"fps": 30.0, "width": 64, "height": 48, "frame_count_header": 10, "codec": "mpeg4"}
    assert isinstance(info["fps"], float)


def test_count_frames_exact(tiny_video, tmp_path):
    path = tiny_video(tmp_path / "tiny.mp4", n_frames=10)
    assert count_frames_exact(path) == 10


def test_video_at_100_fps(tiny_video, tmp_path):
    path = tiny_video(tmp_path / "fast.mp4", n_frames=7, fps=100)
    assert read_video_info(path)["fps"] == 100.0
    assert count_frames_exact(path) == 7


def test_missing_video_raises(tmp_path):
    with pytest.raises(Exception):
        read_video_info(tmp_path / "missing.mp4")
