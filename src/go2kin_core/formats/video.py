"""Video container information with PyAV (no decoding)."""

from pathlib import Path

import av


def _video_stream(container, path):
    if not container.streams.video:
        raise ValueError(f"{path}: no video stream")
    return container.streams.video[0]


def read_video_info(path):
    """Header information of the first video stream; fast, nothing is decoded.

    path    : video file
    returns : dict with
              fps                : float, the stream's average frame rate, Hz
              width, height      : int, pixels
              frame_count_header : int, frame count stored in the container header (0 if not stored)
              codec              : str, codec name (e.g. "h264", "hevc")
    """
    path = Path(path)
    with av.open(str(path)) as container:
        stream = _video_stream(container, path)
        if stream.average_rate is None:
            raise ValueError(f"{path}: video stream has no average frame rate")
        return {
            "fps": float(stream.average_rate),
            "width": int(stream.codec_context.width),
            "height": int(stream.codec_context.height),
            "frame_count_header": int(stream.frames),
            "codec": stream.codec_context.name,
        }


def count_frames_exact(path):
    """Number of video frames, counted by demuxing every packet of the first video stream.

    No frame is decoded, but the whole file is read: slow on long 4K videos, call only where needed.
    Empty packets (PyAV's end-of-stream flush packets) are not counted.
    """
    path = Path(path)
    with av.open(str(path)) as container:
        stream = _video_stream(container, path)
        return sum(1 for packet in container.demux(stream) if packet.size > 0)
