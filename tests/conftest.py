"""Shared fixtures: tiny synthetic videos and the regression folder."""

import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest


def write_tiny_video(path, n_frames=10, width=64, height=48, fps=30):
    """Write a small mpeg4 video with PyAV and return its path.

    path     : output file (.mp4 or .MP4)
    n_frames : number of frames to encode
    width, height : frame size, pixels (even numbers for mpeg4)
    fps      : frame rate, Hz (int or Fraction)
    """
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(fps))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(n_frames):
            img = np.full((height, width, 3), (i * 20) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def tiny_video():
    """The write_tiny_video function, as a fixture."""
    return write_tiny_video


@pytest.fixture
def regression_dir():
    """Absolute path of the converted regression folder; skips if GO2KIN_REGRESSION_DIR is unset."""
    value = os.environ.get("GO2KIN_REGRESSION_DIR")
    if not value:
        pytest.skip("GO2KIN_REGRESSION_DIR is not set")
    path = Path(value).resolve()
    if not path.is_dir():
        pytest.fail(f"GO2KIN_REGRESSION_DIR={value} is not a folder")
    return path


@pytest.fixture
def v1_root():
    """Absolute path of the v1 source data (read only); skips if GO2KIN_V1_ROOT is unset."""
    value = os.environ.get("GO2KIN_V1_ROOT")
    if not value:
        pytest.skip("GO2KIN_V1_ROOT is not set (root of the v1 source data, needed to read "
                    "the v1 calibration and trial.json)")
    path = Path(value).resolve()
    if not path.is_dir():
        pytest.fail(f"GO2KIN_V1_ROOT={value} is not a folder")
    return path
