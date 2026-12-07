"""Go2Kin v1 adapter: convert a trial recorded with Go2Kin v1 into core input files.

This is mostly a "one-off" for us to:
1. test that go2kin-core reproduces V1's results as we build it,
2. convert our trials recorded under V1 (videos, calibration, sync) into go2kin-core input files.

After the above are done, it can be removed, as well as tests/adapters/test_v1.py, tests/regression/, and the tools/pose2d_* scripts that read its output.

--
Writes, into an output folder:

    calibration.json          v1 calibration of the trial's cameras (brown_conrady)
    calibration_pinhole.json  same, distortion dropped (reproduces v1/Pose2Sim triangulation;
                              used only for the regression comparison)
    sync.json                 offsets from v1's trial.json, or zeros for pre-trimmed videos
    subject.json              subject_id, height_m, mass_kg (for go2kin-kinematics; optional)
    adapter_record.json       what was converted, every check run, warnings, SHA-256 of each file
    videos/<trial>_camNN.mp4  byte-identical copies of the v1 videos

v1 layout: <project>/sessions/<session>/<trial>/, with <project>/calibrations/<name>.json
and <project>/subjects/<subject_id>.json. Two cases are recognised:

- new sync: trial.json has sync.offset_frames. Videos are in video/ if it exists, else
  processed/videos/. v1 semantics: synced frame s of camera k = raw frame s +
  offset_frames[k], reference camera 0, all >= 0, which is the core convention, so
  offsets_s[k] = offset_frames[k] / sync.fps.
- legacy trimmed: no sync block and video/synced/ exists. v1 trimmed the videos at sync
  time and did not store the offsets, so all offsets are 0 and the exact frame counts of
  all cameras must be equal. A sync_method key without a sync block (v1 light sync
  before offsets were stored) is recorded in sync.json provenance.

Camera numbers come from the `_GP{n}` suffix of the video file names; camera ID =
f"cam{n:02d}". This adapter is the one place in go2kin-core where finding files by a
filename convention is allowed (CLAUDE.md rules): v1 stores no other camera mapping.

The v1 folder is only read: nothing under it is written, moved or renamed.

CLI:
    python -m go2kin_core.adapters.v1 convert --trial <v1 trial dir> --out <dir>
        [--cameras-json <path>] [--no-subject] [--overwrite]
    python -m go2kin_core.adapters.v1 build-regression --v1-root <dir> --out <dir>
        --cameras-json <path> [--trials <trials.json>] [--overwrite]
"""

import argparse
import copy
import json
import re
import shutil
import sys
import traceback
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from go2kin_core import __version__
from go2kin_core.formats._json import SCHEMA_VERSION, load_json, write_json_atomic
from go2kin_core.formats.calibration import (
    Calibration,
    Camera,
    calibration_from_dict,
    calibration_to_dict,
    rotation_vector_from_matrix,
    write_calibration,
)
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.subject import Subject, subject_from_dict, subject_to_dict, write_subject
from go2kin_core.formats.sync import Sync, sync_from_dict, sync_to_dict, write_sync
from go2kin_core.formats.video import count_frames_exact, read_video_info

ADAPTER_NAME = "go2kin_core.adapters.v1"
CREATED_BY = f"{ADAPTER_NAME} {__version__}"

# Fraction; largest relative difference accepted between a video's average frame rate and
# v1's sync.fps: GoPro nominal rates (e.g. 100 vs 99.9 Hz) differ by < 0.1 % (session 1 spec).
FPS_TOLERANCE = 0.005

CASE_NEW_SYNC = "new_sync"
CASE_LEGACY_TRIMMED = "legacy_trimmed"

PINHOLE_NOTE = "distortion dropped, K/R/t unchanged; reproduces v1/Pose2Sim triangulation, which ignored distortion"
LEGACY_NOTE = "videos pre-trimmed by v1 at sync time; original offsets not stored"

# Files this adapter owns in an output folder (removed first when overwriting).
OUTPUT_JSON = ("calibration.json", "calibration_pinhole.json", "sync.json", "subject.json", "adapter_record.json")

# Default list of regression trials: the copy committed in this repository.
DEFAULT_TRIALS_JSON = Path(__file__).resolve().parents[3] / "tests" / "regression" / "trials.json"


class V1ConversionError(ValueError):
    """A v1 trial could not be converted; the message says what was found."""


def camera_id(n):
    """Core camera ID of v1 camera number n (1 -> 'cam01')."""
    return f"cam{int(n):02d}"


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Finding things in the v1 trial
# ---------------------------------------------------------------------------

def detect_case(trial_dir, trial):
    """Return (case, video_dir) for a v1 trial, or raise V1ConversionError."""
    sync = trial.get("sync")
    video_dir = trial_dir / "video"
    synced_dir = video_dir / "synced"
    processed_videos = trial_dir / "processed" / "videos"

    if isinstance(sync, dict) and "offset_frames" in sync:
        if video_dir.is_dir():
            return CASE_NEW_SYNC, video_dir
        if processed_videos.is_dir():
            return CASE_NEW_SYNC, processed_videos
        raise V1ConversionError(
            f"{trial_dir}: trial.json has sync.offset_frames but neither video/ nor processed/videos/ exists")
    if "sync" not in trial and synced_dir.is_dir():
        return CASE_LEGACY_TRIMMED, synced_dir

    found = [
        f"'sync' in trial.json: {'sync' in trial}",
        f"sync.offset_frames: {isinstance(sync, dict) and 'offset_frames' in sync}",
        f"sync_method: {trial.get('sync_method')!r}",
        f"video/: {video_dir.is_dir()}",
        f"video/synced/: {synced_dir.is_dir()}",
        f"processed/videos/: {processed_videos.is_dir()}",
    ]
    raise V1ConversionError(
        f"{trial_dir}: unknown v1 layout. Expected either sync.offset_frames in trial.json (new sync) "
        f"or no sync block and a video/synced/ folder (legacy trimmed). Found: " + "; ".join(found))


def find_videos(video_dir, trial_name):
    """Map v1 camera number -> video path, from files named <trial>_GP{n}.MP4 in video_dir."""
    pattern = re.compile(rf"^{re.escape(trial_name)}_GP(\d+)\.mp4$", re.IGNORECASE)
    videos = {}
    for path in sorted(video_dir.iterdir()):
        match = pattern.match(path.name)
        if not path.is_file() or not match:
            continue
        n = int(match.group(1))
        if n in videos:
            raise V1ConversionError(f"{video_dir}: two videos for camera {n}: {videos[n].name}, {path.name}")
        videos[n] = path
    if not videos:
        raise V1ConversionError(f"{video_dir}: no video named {trial_name}_GP<n>.MP4")
    return dict(sorted(videos.items()))


# ---------------------------------------------------------------------------
# Building the core files
# ---------------------------------------------------------------------------

def build_calibration(v1_cal, cam_numbers, cameras_json, source_file, source_sha256, warnings):
    """Calibration (brown_conrady) of the trial's cameras from a v1 calibration dict."""
    cameras = {}
    v1_cameras = v1_cal["cameras"]
    for n in cam_numbers:
        c = v1_cameras[str(n)]
        if c.get("fisheye", False):
            raise V1ConversionError(
                f"{source_file}: camera {n} has fisheye: true; conversion of fisheye calibrations is "
                "not defined yet (ask Francois)")
        if c.get("ignore", False):
            warnings.append(f"{source_file}: camera {n} has ignore: true in the v1 calibration but is used by the trial")
        serial, lens_mode = None, None
        if cameras_json is not None:
            entry = cameras_json.get("cameras", {}).get(str(n))
            if entry is None:
                warnings.append(f"cameras.json has no camera {n}; serial and lens_mode left null")
            else:
                serial = entry.get("serial")
                lens = entry.get("lens")
                lens_mode = lens.lower() if isinstance(lens, str) else None
        try:
            rotation = rotation_vector_from_matrix(np.array(c["rotation"], dtype=np.float64))
        except ValueError as exc:
            raise V1ConversionError(f"{source_file}: camera {n} rotation: {exc}") from exc
        cameras[camera_id(n)] = Camera(
            size=(int(c["size"][0]), int(c["size"][1])),
            model="brown_conrady",
            matrix=np.array(c["matrix"], dtype=np.float64),
            distortions=np.array(c["distortions"], dtype=np.float64),
            estimated_coefficients=["k1", "k2", "p1", "p2", "k3"],  # v1 fitted all five
            rotation=rotation,
            translation=np.array(c["translation"], dtype=np.float64),
            quality={"intrinsic_rms_px": c.get("error"), "intrinsic_frames": c.get("grid_count")},
            metadata={"serial": serial, "lens_mode": lens_mode, "zoom": None, "intrinsics_source": None},
        )

    charuco = v1_cal.get("charuco", {})
    square_cm = charuco.get("square_size_overide_cm")  # v1 spelling
    board = {
        "type": "charuco",
        "columns": charuco.get("columns"),
        "rows": charuco.get("rows"),
        # cm -> m in decimal, so 11.9 cm gives 0.119 rather than 0.11900000000000001
        "square_size_m": None if square_cm is None else float(Decimal(str(square_cm)) / 100),
        "marker_ratio": charuco.get("aruco_scale"),
        "dictionary": charuco.get("dictionary"),
    }
    dropped = sorted(camera_id(k) for k in v1_cameras if int(k) not in cam_numbers)
    provenance = {
        "converted_from": "go2kin_v1",
        "source_file": source_file,
        "source_sha256": source_sha256,
        "v1_charuco": charuco,
        "dropped_cameras": dropped,
    }
    return Calibration(
        cameras=cameras,
        created_by=CREATED_BY,
        created_at=_now(),
        extrinsics_quality={"bundle_rms_px": None, "n_points": None},  # v1 never saved them
        board=board,
        provenance=provenance,
    )


def pinhole_version(calibration):
    """Same calibration with distortion dropped (model pinhole); K, R, t unchanged."""
    pinhole = copy.deepcopy(calibration)
    for cam in pinhole.cameras.values():
        cam.model = "pinhole"
        cam.distortions = np.zeros(5, dtype=np.float64)
        cam.estimated_coefficients = []
    pinhole.provenance["derived"] = PINHOLE_NOTE
    return pinhole


def build_sync(case, trial, cam_numbers, v1_cal):
    """Sync from the v1 trial.json (new sync) or zero offsets (legacy trimmed)."""
    if case == CASE_LEGACY_TRIMMED:
        provenance = {"converted_from": "go2kin_v1", "note": LEGACY_NOTE}
        if "sync_method" in trial:
            provenance["v1_sync_method"] = trial["sync_method"]
        return Sync(
            status="synced",
            method="v1_trimmed",
            reference_camera=camera_id(min(cam_numbers)),
            offsets_s={camera_id(n): 0.0 for n in cam_numbers},
            method_params=None,
            quality=None,
            provenance=provenance,
        )

    sync = trial["sync"]
    method = trial.get("sync_method")
    if method not in ("light", "audio"):
        raise V1ConversionError(
            f"trial.json: sync_method is {method!r}; only 'light' and 'audio' are defined for new sync (ask Francois)")
    fps = float(sync["fps"])
    reference = int(sync["reference_cam"])
    offset_frames = {int(k): int(v) for k, v in sync["offset_frames"].items()}
    if reference not in cam_numbers:
        raise V1ConversionError(f"trial.json: sync.reference_cam {reference} has no video in the trial")

    method_params = None
    if method == "light":
        rois = {camera_id(n): v1_cal["cameras"][str(n)]["led_roi"]
                for n in cam_numbers if "led_roi" in v1_cal["cameras"][str(n)]}
        if rois:
            method_params = {"led_roi_px": rois}
    return Sync(
        status="synced",
        method=method,
        reference_camera=camera_id(reference),
        offsets_s={camera_id(n): offset_frames[n] / fps for n in cam_numbers},
        method_params=method_params,
        quality=None,
        provenance={
            "converted_from": "go2kin_v1",
            "source": "trial.json sync block",
            "estimated_by": f"go2kin v1 {method}_sync",
            "source_offsets_frames": {camera_id(n): offset_frames[n] for n in cam_numbers},
            "source_fps": fps,
        },
    )


# ---------------------------------------------------------------------------
# Conversion of one trial
# ---------------------------------------------------------------------------

def _prepare_out_dir(out_dir, trial_dir, overwrite):
    if out_dir == trial_dir or trial_dir in out_dir.parents:
        raise V1ConversionError(f"{out_dir}: output folder is inside the v1 trial folder, which is read only")
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise V1ConversionError(f"{out_dir}: output folder is not empty (use --overwrite)")
        # Remove only the files this adapter writes; anything else in the folder is left alone.
        for name in OUTPUT_JSON:
            (out_dir / name).unlink(missing_ok=True)
        videos = out_dir / "videos"
        if videos.is_dir():
            for path in videos.glob("*_cam[0-9][0-9].mp4"):
                path.unlink()
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)


def convert_v1_trial(trial_dir, out_dir, cameras_json=None, subject=True, overwrite=False):
    """Convert one Go2Kin v1 trial into core input files in out_dir.

    trial_dir    : v1 trial folder, <project>/sessions/<session>/<trial>/
    out_dir      : output folder (created; must be empty unless overwrite)
    cameras_json : v1 cameras.json (camera number -> serial, lens), or None
    subject      : False to skip subject.json (CLI --no-subject)
    overwrite    : allow writing into a non-empty out_dir
    returns      : the conversion record (also written to out_dir/adapter_record.json)
    Raises V1ConversionError when the trial does not pass a check; nothing is written then.
    """
    trial_dir = Path(trial_dir).resolve()
    out_dir = Path(out_dir).resolve()
    project_dir = trial_dir.parents[2]
    warnings = []
    checks = []

    def check(name, passed, detail, camera=None):
        entry = {"name": name}
        if camera is not None:
            entry["camera"] = camera
        entry.update(passed=bool(passed), detail=detail)
        checks.append(entry)
        if not passed:
            raise V1ConversionError(f"{trial_dir}: check {name!r} failed" + (f" for {camera}" if camera else "")
                                    + f": {detail}")

    trial_json = trial_dir / "trial.json"
    if not trial_json.is_file():
        raise V1ConversionError(f"{trial_dir}: no trial.json")
    trial = load_json(trial_json)
    trial_name = trial.get("trial_name", trial_dir.name)
    if trial_name != trial_dir.name:
        warnings.append(f"trial.json trial_name {trial_name!r} differs from the folder name {trial_dir.name!r}")

    # 1. Case
    case, video_dir = detect_case(trial_dir, trial)

    # 2. Cameras
    videos = find_videos(video_dir, trial_name)
    cam_numbers = list(videos)
    cameras_used = trial.get("cameras_used")
    if isinstance(cameras_used, list) and len(cameras_used) != len(cam_numbers):
        warnings.append(f"trial.json lists {len(cameras_used)} cameras_used but {len(cam_numbers)} videos were found")

    cal_name = trial.get("calibration_file")
    if not cal_name:
        raise V1ConversionError(f"{trial_json}: no calibration_file")
    cal_path = project_dir / "calibrations" / f"{cal_name}.json"
    if not cal_path.is_file():
        raise V1ConversionError(f"{trial_dir}: calibration {cal_path} not found")
    v1_cal = load_json(cal_path)
    for n in cam_numbers:
        check("camera_in_calibration", str(n) in v1_cal.get("cameras", {}),
              f"v1 camera {n} in {cal_path.name}", camera_id(n))
    if case == CASE_NEW_SYNC:
        offset_keys = {int(k) for k in trial["sync"]["offset_frames"]}
        for n in cam_numbers:
            check("camera_has_offset", n in offset_keys, f"v1 camera {n} in sync.offset_frames", camera_id(n))
        extra = sorted(offset_keys - set(cam_numbers))
        if extra:
            warnings.append(f"sync.offset_frames has cameras without video: {extra}")

    cams_json = None
    if cameras_json is not None:
        cams_json = load_json(cameras_json)
        if isinstance(cameras_used, list):
            for n in cam_numbers:
                serial = cams_json.get("cameras", {}).get(str(n), {}).get("serial")
                if serial is not None and serial not in cameras_used:
                    warnings.append(f"{camera_id(n)}: serial {serial} from cameras.json is not in trial.json cameras_used")

    # 3. Video checks on the sources (read only), before anything is written
    cam_records = {}
    for n, src in videos.items():
        cid = camera_id(n)
        info = read_video_info(src)
        cal_size = list(v1_cal["cameras"][str(n)]["size"])
        check("resolution_matches_calibration", [info["width"], info["height"]] == cal_size,
              f"video {info['width']}x{info['height']}, calibration {cal_size[0]}x{cal_size[1]}", cid)
        if case == CASE_NEW_SYNC:
            sync_fps = float(trial["sync"]["fps"])
            rel = abs(info["fps"] - sync_fps) / sync_fps
            check("fps_matches_sync_fps", rel <= FPS_TOLERANCE,
                  f"video {info['fps']:.4f} Hz, sync.fps {sync_fps} Hz, difference {rel:.3%} "
                  f"(tolerance {FPS_TOLERANCE:.1%})", cid)
        cam_records[cid] = {
            "v1_camera_number": n,
            "source_video": str(src),
            "output_video": f"videos/{trial_name}_{cid}.mp4",
            "sha256": None,
            "size_bytes": src.stat().st_size,
            "fps": info["fps"],
            "resolution": [info["width"], info["height"]],
            "codec": info["codec"],
            "frame_count_header": info["frame_count_header"],
            "frame_count_exact": None,
        }
    if case == CASE_LEGACY_TRIMMED:
        for cid, rec in cam_records.items():
            rec["frame_count_exact"] = count_frames_exact(rec["source_video"])
        counts = {cid: rec["frame_count_exact"] for cid, rec in cam_records.items()}
        check("trimmed_frame_counts_equal", len(set(counts.values())) == 1, f"exact frame counts {counts}")

    # 4-7. Build the core files in memory (build steps may raise before anything is written)
    source_file = cal_path.relative_to(project_dir).as_posix()
    calibration = build_calibration(v1_cal, cam_numbers, cams_json, source_file, sha256_file(cal_path), warnings)
    sync = build_sync(case, trial, cam_numbers, v1_cal)

    subject_obj, subject_status = None, None
    if not subject:
        subject_status = "skipped (--no-subject)"
    else:
        subject_id = trial.get("subject_id")
        subject_path = project_dir / "subjects" / f"{subject_id}.json"
        if subject_id is None or not subject_path.is_file():
            subject_status = f"missing: {subject_path}"
            warnings.append(f"subject file {subject_path} not found; subject.json not written")
        else:
            v1_subject = load_json(subject_path)
            if v1_subject.get("subject_id") != subject_id:
                warnings.append(f"{subject_path.name}: subject_id {v1_subject.get('subject_id')!r} "
                                f"differs from trial.json subject_id {subject_id!r}")
            subject_obj = Subject(subject_id=str(v1_subject.get("subject_id")),
                                  height_m=v1_subject.get("height_m"), mass_kg=v1_subject.get("mass_kg"))
            subject_status = f"written from {subject_path.relative_to(project_dir).as_posix()}"

    # Validate every output against its schema before writing anything
    calibration_from_dict(calibration_to_dict(calibration))
    calibration_from_dict(calibration_to_dict(pinhole_version(calibration)))
    sync_from_dict(sync_to_dict(sync))
    if subject_obj is not None:
        subject_from_dict(subject_to_dict(subject_obj))

    # Write
    _prepare_out_dir(out_dir, trial_dir, overwrite)
    files_written = {}
    for cid, rec in cam_records.items():
        dst = out_dir / rec["output_video"]
        shutil.copy2(rec["source_video"], dst)
        size = dst.stat().st_size
        check("copy_size_matches_source", size == rec["size_bytes"],
              f"copy {size} bytes, source {rec['size_bytes']} bytes", cid)
        rec["sha256"] = sha256_file(dst)
        files_written[rec["output_video"]] = rec["sha256"]

    write_calibration(out_dir / "calibration.json", calibration)
    write_calibration(out_dir / "calibration_pinhole.json", pinhole_version(calibration))
    write_sync(out_dir / "sync.json", sync)
    names = ["calibration.json", "calibration_pinhole.json", "sync.json"]
    if subject_obj is not None:
        write_subject(out_dir / "subject.json", subject_obj)
        names.append("subject.json")
    for name in names:
        files_written[name] = sha256_file(out_dir / name)

    record = {
        "schema_version": SCHEMA_VERSION,
        "kind": "go2kin.adapter_record",
        "adapter": {"name": ADAPTER_NAME, "version": __version__},
        "created_at": _now(),
        "source_trial": str(trial_dir),
        "source_trial_json": str(trial_json),
        "source_calibration": str(cal_path),
        "trial_name": trial_name,
        "case": case,
        "source_video_dir": str(video_dir),
        "cameras": cam_records,
        "subject": subject_status,
        "checks": checks,
        "warnings": warnings,
        "files_written": files_written,
    }
    write_json_atomic(out_dir / "adapter_record.json", record)
    return record


# ---------------------------------------------------------------------------
# Regression folder
# ---------------------------------------------------------------------------

def build_regression(v1_root, out_dir, cameras_json, trials_json=DEFAULT_TRIALS_JSON, overwrite=False, log=print):
    """Convert every trial listed in trials_json into out_dir/<trial>/ and write regression_index.json.

    v1_root      : root of the v1 data (read only); trial paths in trials_json are relative to it
    out_dir      : regression folder
    cameras_json : v1 cameras.json
    trials_json  : list of regression trials (default: tests/regression/trials.json of this repo)
    returns      : the index dict. A failing trial does not stop the others; its error is in the index.
    """
    v1_root = Path(v1_root).resolve()
    out_dir = Path(out_dir).resolve()
    trials_json = Path(trials_json).resolve()
    if not trials_json.is_file():
        raise V1ConversionError(f"{trials_json}: trials list not found (pass --trials)")
    trials = load_json(trials_json)["trials"]
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = {}
    for t in trials:
        trial_dir = v1_root / Path(t["path"])
        name = trial_dir.name
        log(f"[{name}] converting {trial_dir}")
        entry = {
            "case": t.get("case"),
            "notes": t.get("notes"),
            "v1_sync": t.get("v1_sync"),
            "source_trial": str(trial_dir),
            "v1_processed_dir": str(trial_dir / "processed"),
            "output_dir": str(out_dir / name),
            "status": None,
            "adapter_case": None,
            "cameras": None,
            "warnings": [],
            "error": None,
        }
        try:
            record = convert_v1_trial(trial_dir, out_dir / name, cameras_json=cameras_json, overwrite=overwrite)
            entry.update(status="ok", adapter_case=record["case"], warnings=record["warnings"],
                         cameras={cid: rec["output_video"] for cid, rec in record["cameras"].items()})
            for w in record["warnings"]:
                log(f"[{name}] warning: {w}")
            log(f"[{name}] ok")
        except Exception as exc:  # one failing trial must not stop the others
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            log(f"[{name}] FAILED: {exc}")
            if not isinstance(exc, V1ConversionError):
                log(traceback.format_exc())
        entries[name] = entry

    index = {
        "schema_version": SCHEMA_VERSION,
        "kind": "go2kin.regression_index",
        "created_at": _now(),
        "adapter": {"name": ADAPTER_NAME, "version": __version__},
        "v1_root": str(v1_root),
        "trials_list": str(trials_json),
        "trials": entries,
    }
    write_json_atomic(out_dir / "regression_index.json", index)
    failed = [n for n, e in entries.items() if e["status"] != "ok"]
    log(f"{len(entries) - len(failed)} of {len(entries)} trials converted" + (f"; failed: {failed}" if failed else ""))
    return index


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m go2kin_core.adapters.v1",
                                     description="Convert Go2Kin v1 trials into go2kin-core input files.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="convert one v1 trial")
    p.add_argument("--trial", required=True, type=Path, help="v1 trial folder")
    p.add_argument("--out", required=True, type=Path, help="output folder")
    p.add_argument("--cameras-json", type=Path, help="v1 cameras.json (camera number -> serial)")
    p.add_argument("--no-subject", action="store_true", help="do not write subject.json")
    p.add_argument("--overwrite", action="store_true", help="allow a non-empty output folder")

    p = sub.add_parser("build-regression", help="convert the regression trials")
    p.add_argument("--v1-root", required=True, type=Path, help="root of the v1 data (read only)")
    p.add_argument("--out", required=True, type=Path, help="regression folder")
    p.add_argument("--cameras-json", required=True, type=Path, help="v1 cameras.json")
    p.add_argument("--trials", type=Path, default=DEFAULT_TRIALS_JSON, help="trials list (default: %(default)s)")
    p.add_argument("--overwrite", action="store_true", help="allow non-empty trial output folders")

    args = parser.parse_args(argv)
    if args.command == "convert":
        try:
            record = convert_v1_trial(args.trial, args.out, cameras_json=args.cameras_json,
                                      subject=not args.no_subject, overwrite=args.overwrite)
        except ValueError as exc:  # V1ConversionError, or a schema validation error
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for w in record["warnings"]:
            print(f"warning: {w}")
        print(f"converted {record['trial_name']} ({record['case']}, {len(record['cameras'])} cameras) -> {args.out}")
        return 0

    index = build_regression(args.v1_root, args.out, args.cameras_json, trials_json=args.trials,
                             overwrite=args.overwrite)
    return 0 if all(e["status"] == "ok" for e in index["trials"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
