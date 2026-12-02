"""Time alignment between cameras."""


def offsets_in_frames(offsets_s, fps):
    """Whole-frame shift per camera: round(offsets_s[k] * fps[k]) (ours).

    offsets_s : dict camera ID -> offset (s), from sync.json; time in camera k's video
                = common time + offsets_s[k]
    fps       : dict camera ID -> frame rate (Hz), read from each video
    returns   : dict camera ID -> int, frames to skip at the start of camera k
                so that its frame s + shift aligns with common frame s
                (Python round: halves round to the even integer)
    """
    return {cam: int(round(offsets_s[cam] * fps[cam])) for cam in offsets_s}
