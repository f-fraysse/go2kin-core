"""Draw what is in a pose2d.h5 on the video frames: one PNG per frame, cameras tiled.

For each requested frame, every camera's tile shows the decoded video frame, every
detection's box, its keypoints (those that are not NaN) and its detection index (its slot in
pose2d.h5). Frames are decoded with the pose2d stage's own decoder (read_frames).

Without --ids: frame numbers are on the common timeline when the run folder has
inputs/sync.json with status "synced": camera k then shows its own frame s + shift_k,
shift_k = offsets_in_frames (sync.md). Without it, every camera shows its own frame s.
Detections are coloured by detection index.

With --ids <ids.h5> (docs/formats/ids.md): frame numbers are common frames of that file, and
camera k's tile shows its frame camera_frame[s, k] ("no frame" where it is -1). Detections are
coloured by person (the row of the person axis, labelled "d pN"); detections in no person are
grey; detections marked in duplicate_of are drawn dashed and labelled "d->k".

Videos come from --videos cam01=PATH ..., or from --trial-dir: a trial folder converted by the
v1 adapter, whose adapter_record.json names each camera's video (as in pose2d_run_regression.py).

Writes <output dir>/frame_<s:06d>.png. Checking tool, not part of the package; it may be
replaced once the core is finished. Usage (go2kin-core env):
    python tools/pose2d_overlay.py --run-dir <trial>/runs/pose2d_interval1 --trial-dir <trial>
        --frame-range 0 800 100 --output-dir <out> [--ids <trial>/runs/pose2d_interval1/ids.h5]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

from go2kin_core.formats.ids_formats import read_ids
from go2kin_core.formats.pose2d_formats import read_pose2d
from go2kin_core.formats.sync import read_sync
from go2kin_core.methods.time import offsets_in_frames
from go2kin_core.pipeline.pose2d_stage import read_frames

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

MAX_TILE_WIDTH_PX = 1600   # output size per camera tile, pixels; a 4K frame is shown at 1600 px wide
GREY = "0.6"               # colour of detections not assigned to a person


def trial_videos(trial_dir):
    """Videos (camera ID -> absolute path) named in a converted trial's adapter_record.json."""
    record = json.loads((trial_dir / "adapter_record.json").read_text(encoding="utf-8"))
    return {cam_id: (trial_dir / cam["output_video"]).resolve() for cam_id, cam in record["cameras"].items()}


def parse_videos(items):
    """["cam01=PATH", ...] -> {camera ID: absolute path}."""
    videos = {}
    for item in items:
        cam_id, sep, path = item.partition("=")
        if not sep:
            raise ValueError(f"--videos: expected cam01=PATH, got {item!r}")
        videos[cam_id] = Path(path).resolve()
    return videos


def camera_shifts(run_dir, cameras):
    """Per camera, the shift from common frame to its own frame (0 without a synced sync.json)."""
    sync_path = run_dir / "inputs" / "sync.json"
    if not sync_path.is_file():
        return {cam_id: 0 for cam_id in cameras}, "no sync.json: own frame numbers"
    sync = read_sync(sync_path)
    if sync.status != "synced":
        return {cam_id: 0 for cam_id in cameras}, f"sync status {sync.status}: own frame numbers"
    shifts = offsets_in_frames(sync.offsets_s, {cam_id: cam.fps for cam_id, cam in cameras.items()})
    return shifts, f"synced, reference {sync.reference_camera}, shifts {shifts}"


def frames_in_step(videos, cam_ids, targets):
    """Yield (s, {camera ID: BGR image or None}) for each requested frame s, in the order given.

    targets : list of (s, {camera ID: own frame to show}), own frames increasing per camera
    All videos are decoded together, front to back, so that only one image per camera is held.
    A camera whose own frame is negative or outside its video gets None.
    """
    decoders = {cam_id: read_frames(videos[cam_id]) for cam_id in cam_ids}
    position = {cam_id: -1 for cam_id in cam_ids}     # index of the last image decoded
    current = {cam_id: None for cam_id in cam_ids}
    for s, own_frames in targets:
        images = {}
        for cam_id in cam_ids:
            target = own_frames[cam_id]
            while position[cam_id] < target and current[cam_id] is not False:
                current[cam_id] = next(decoders[cam_id], False)
                position[cam_id] += 1
            ok = target >= 0 and position[cam_id] == target and current[cam_id] is not False
            images[cam_id] = current[cam_id] if ok else None
        yield s, images
    for decoder in decoders.values():
        decoder.close()


def detection_colours(n_detections, person_ids_row):
    """Colour of each detection slot: by person when person IDs are given, else by detection index.

    person_ids_row : int (P,) detection index per person in this camera, or None
    """
    palette = plt.get_cmap("tab10").colors
    if person_ids_row is None:
        return [palette[d % 10] for d in range(n_detections)]
    colours = [GREY] * n_detections
    for person, d in enumerate(person_ids_row):
        if 0 <= d < n_detections:
            colours[d] = palette[person % 10]
    return colours


def draw_tile(ax, image, cam_id, cam, own_frame, person_ids_row, flags_row):
    """One camera: the image, then every detection's box, keypoints and index.

    person_ids_row : int (P,), ids[s, :, k] of ids.h5, or None
    flags_row      : int (D,), duplicate_of[s, k] of ids.h5 (-1 = not marked), or None
    """
    ax.set_axis_off()
    width, height = cam.image_size
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    if image is None or not 0 <= own_frame < cam.n_frames:
        ax.set_facecolor("black")
        ax.set_title(f"{cam_id}  frame {own_frame}: no frame", fontsize=11)
        return
    ax.imshow(image[..., ::-1], extent=(-0.5, width - 0.5, height - 0.5, -0.5))   # BGR -> RGB
    n = int(cam.n_detections[own_frame])
    colours = detection_colours(n, person_ids_row)
    for d in range(n):
        x1, y1, x2, y2 = cam.bboxes[own_frame, d]
        flagged = flags_row is not None and flags_row[d] >= 0
        style = "--" if flagged else "-"
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=colours[d],
                               linestyle=style, linewidth=1.5))
        points = cam.keypoints[own_frame, d]                                        # (K, 2), NaN where missing
        ax.scatter(points[:, 0], points[:, 1], s=6, color=colours[d],
                   facecolors="none" if flagged else colours[d])
        person = [p for p, k in enumerate(person_ids_row) if k == d] if person_ids_row is not None else []
        label = f"{d}->{flags_row[d]}" if flagged else f"{d} p{person[0]}" if person else f"{d}"
        ax.text(x1, y1, label, color="white", fontsize=10, va="bottom",
                bbox={"facecolor": colours[d], "edgecolor": "none", "pad": 1})
    ax.set_title(f"{cam_id}  frame {own_frame}  ({n} detections)", fontsize=11)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, type=Path, help="run folder holding pose2d.h5")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trial-dir", type=Path, help="converted trial folder (videos from adapter_record.json)")
    source.add_argument("--videos", nargs="+", metavar="CAM=PATH", help="video of each camera")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--frames", nargs="+", type=int, help="frame numbers")
    which.add_argument("--frame-range", nargs=3, type=int, metavar=("START", "STOP", "STEP"),
                       help="frames START, START+STEP, ... below STOP")
    parser.add_argument("--output-dir", required=True, type=Path, help="folder for the PNG files")
    parser.add_argument("--ids", type=Path, help="ids.h5: colour by person, dashed duplicates, frames from camera_frame")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    pose2d = read_pose2d(run_dir / "pose2d.h5")
    cam_ids = list(pose2d.cameras)
    videos = trial_videos(args.trial_dir.resolve()) if args.trial_dir else parse_videos(args.videos)
    for cam_id in cam_ids:
        if cam_id not in videos:
            raise ValueError(f"{cam_id}: no video given")
        if not videos[cam_id].is_file():
            raise FileNotFoundError(f"{cam_id}: video {videos[cam_id]} not found")
        if videos[cam_id].name != pose2d.cameras[cam_id].video_file:
            raise ValueError(f"{cam_id}: video {videos[cam_id].name} is not the one pose2d.h5 was made from "
                             f"({pose2d.cameras[cam_id].video_file})")
    frames = sorted(set(args.frames if args.frames else range(*args.frame_range)))
    ids = read_ids(args.ids.resolve()) if args.ids else None
    if ids is None:
        shifts, sync_note = camera_shifts(run_dir, pose2d.cameras)
        print(sync_note)
        targets = [(s, {cam_id: s + shifts[cam_id] for cam_id in cam_ids}) for s in frames]
    else:
        if sorted(ids.cameras) != sorted(cam_ids):
            raise ValueError(f"--ids: cameras {list(ids.cameras)} are not those of pose2d.h5 {cam_ids}")
        if frames and (frames[0] < 0 or frames[-1] >= ids.n_frames):
            raise ValueError(f"--ids: frames must be in 0 .. {ids.n_frames - 1} (common frames of ids.h5)")
        column = {cam_id: ids.cameras.index(cam_id) for cam_id in cam_ids}       # camera axis of ids.h5
        for cam_id in cam_ids:
            if ids.camera_frame[:, column[cam_id]].max(initial=-1) >= pose2d.cameras[cam_id].n_frames:
                raise ValueError(f"--ids: camera_frame of {cam_id} goes beyond its {pose2d.cameras[cam_id].n_frames} "
                                 "frames in pose2d.h5; ids.h5 is not from this run folder")
        print(f"frames: common frames of {args.ids.name}, each camera's frame from camera_frame")
        targets = [(s, {cam_id: int(ids.camera_frame[s, column[cam_id]]) for cam_id in cam_ids}) for s in frames]
    own_frames = dict(targets)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    n_cols = 1 if len(cam_ids) == 1 else 2
    n_rows = -(-len(cam_ids) // n_cols)
    width, height = pose2d.cameras[cam_ids[0]].image_size
    scale = min(1.0, MAX_TILE_WIDTH_PX / width)
    figsize = (n_cols * width * scale / 100, n_rows * height * scale / 100 + 0.8)   # inches at 100 dpi

    for s, images in frames_in_step(videos, cam_ids, targets):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=100, squeeze=False)
        for c, cam_id in enumerate(cam_ids):
            person_row = ids.ids[s, :, column[cam_id]] if ids is not None else None
            flags_row = ids.duplicate_of[s, column[cam_id]] if ids is not None else None
            draw_tile(axes.flat[c], images[cam_id], cam_id, pose2d.cameras[cam_id], own_frames[s][cam_id],
                      person_row, flags_row)
        for ax in list(axes.flat)[len(cam_ids):]:
            ax.set_axis_off()
        fig.suptitle(f"{run_dir.name}  frame {s}", fontsize=13, y=1 - 0.2 / figsize[1])
        fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=1 - 0.8 / figsize[1], wspace=0.01, hspace=0.06)
        path = output_dir / f"frame_{s:06d}.png"
        fig.savefig(path)
        plt.close(fig)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
