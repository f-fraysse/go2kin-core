"""Compare a pose2d run (pose2d.h5) with Go2Kin v1's 2D output (Pose2Sim OpenPose-style JSON).

For each trial in <regression dir>/regression_index.json (or those named with --trials):

- v1's 2D output is <v1 processed dir>/pose/<trial>_GP{n}_json/<trial>_GP{n}_{frame:06d}.json,
  one file per frame per camera, keypoints in rtmlib's HALPE_26 order (Pose2Sim builds
  PoseTracker with to_openpose=False). The v1 processed folder is the index's
  v1_processed_dir taken relative to the index's v1_root, joined to --v1-root (the index
  holds paths from the machine that built it). _GP{n} maps to a camera ID through
  adapter_record.json's v1_camera_number. Any other layout, or a frame count that differs
  from the pose2d run, stops the tool.
- v1 detection: a person with at least one keypoint that is finite with score > 0. Persons
  with no such keypoint (Pose2Sim's all-NaN placeholders: sorting slots, exception
  frames) are counted separately and are not detections.
- Valid keypoint: v2 coordinates not NaN (the pose2d stage masks scores <= 0); v1 finite with score > 0.
- Distance statistics (median / p95 / max per keypoint) are given twice: over all keypoints
  valid in both, and over those with score >= HIGH_SCORE in both v1 and v2 (reporting only;
  nothing is filtered in the data).
- Per camera and frame, v2 detections are matched to v1 detections with the Hungarian
  algorithm on mean keypoint distance over keypoints valid in both; pairs with nothing in
  common or further apart than MATCH_THRESHOLD_PX count as unmatched.
- Unmatched v1 detections on a frame where v2 has no detection are fallback candidates
  (fallback_candidate = 1): rtmlib's RTMPose, given no box, runs on the whole image. This
  tool runs no model; the candidates are labelled by a separate check that reruns RTMPose
  on the whole image (b1_fallback_check.py, in the comparison's diagnostics folder) and
  writes <out>/<trial>/fallback_check.csv (camera, frame, v1_slot, distance_px, label).
  The summary reads the labels from there: "fallback" (reproduced) or "other"; candidates
  without a label count as "unchecked". Unmatched v1 detections that are not candidates
  are "other".
- Unmatched v2 detections are classified by re-running Pose2Sim's post-processing on the
  v2 detections of the frame: "low_score" (mean keypoint score <= 0.5, dropped by
  Pose2Sim), "nms" (removed by its pose-level NMS), otherwise "other". The number of
  matched v2 detections that this simulation would drop is reported as a sanity check.
- Trials whose v1 Config.toml [pose] settings differ from the pose2d run (models or
  detection frequency) are labelled and reported in their own section.

Writes to <out>/<trial>/: <cam>.csv (one row per matched pair, plus one row per frame
without pairs), <cam>_unmatched.csv, <cam>_distance.png, keypoints.csv (per camera and
keypoint), summary.csv and summary.md; and <out>/summary.md over all trials.

Regression tooling, not part of the package. Usage (go2kin-core env):
    python tools/pose2d_compare_v1.py --regression-dir <dir> --v1-root <v1_source> --run-id pose2d_interval4
        --out <compare dir>/pose2d_v1_vs_v2 [--trials walk_001 ...]
"""

import argparse
import csv
import json
import re
import sys
import tomllib
from pathlib import Path, PureWindowsPath

import matplotlib
import numpy as np
from scipy.optimize import linear_sum_assignment

from go2kin_core.formats.pose2d_formats import read_pose2d
from go2kin_core.formats.run_record import read_run_record

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)

# Pixels; pairs further apart (mean keypoint distance) are unmatched. Belongs to this
# comparison only, not to the pipeline: session 2 Part B spec, Step B1b.
MATCH_THRESHOLD_PX = 100.0
# Keypoint score; second set of distance statistics over keypoints scoring at least this in
# both v1 and v2. Reporting only, belongs to this comparison: low-score keypoints can jump far
# on tiny pixel differences (SimCC peak flips). Set with Francois, Part B, 4 Dec 2026.
HIGH_SCORE = 0.5
FALLBACK_LABELS_FILE = "fallback_check.csv"
# v1 settings the pose2d stage reproduces; a trial whose v1 [pose] differs is reported separately.
# Pose2Sim's post-processing of rtmlib's output, re-implemented only to classify unmatched v2
# detections: average_likelihood_threshold_pose in every trial's Config.toml [pose], and the
# pose-level NMS IoU hardcoded in Pose2Sim poseEstimation.py:372.
POSE2SIM_MEAN_SCORE = 0.5
POSE2SIM_NMS_IOU = 0.45
V1_PERFORMANCE = {"pose_model": "Body_with_feet", "mode": "performance"}
MODEL_LABELS = {"balanced": "different models (v1 balanced: YOLOX-m + RTMPose-m 256x192)"}
V1_FILE = re.compile(r"^(?P<trial>.+)_GP(?P<n>\d+)_(?P<frame>\d{6})\.json$")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------

def v1_processed_dir(index, entry, v1_root):
    """The trial's v1 processed folder, re-rooted from the index's v1_root to v1_root."""
    relative = PureWindowsPath(entry["v1_processed_dir"]).relative_to(PureWindowsPath(index["v1_root"]))
    path = Path(v1_root, *relative.parts)
    if not path.is_dir():
        raise FileNotFoundError(f"v1 processed folder {path} not found")
    return path


def v1_pose_settings(processed_dir):
    """The [pose] table of v1's Config.toml for this trial."""
    with open(processed_dir / "Config.toml", "rb") as f:
        return tomllib.load(f)["pose"]


def setting_label(pose_settings, detection_interval):
    """None if v1 ran what the pose2d stage ran (models and detection interval), else a label."""
    if pose_settings.get("mode") != V1_PERFORMANCE["mode"]:
        return MODEL_LABELS.get(pose_settings.get("mode"), f"different models (v1 mode {pose_settings.get('mode')!r})")
    if pose_settings.get("pose_model") != V1_PERFORMANCE["pose_model"]:
        return f"different models (v1 pose_model {pose_settings.get('pose_model')!r})"
    if pose_settings.get("det_frequency") != detection_interval:
        return f"different detection interval (v1 det_frequency {pose_settings.get('det_frequency')})"
    return None


def v1_camera_folders(pose_dir, trial, camera_numbers):
    """{camera ID: v1 JSON folder}; raises if the layout is not <trial>_GP{n}_json per camera."""
    entries = sorted(pose_dir.iterdir())
    pattern = re.compile(rf"^{re.escape(trial)}_GP(\d+)_json$")
    folders = {}
    for entry in entries:
        m = pattern.match(entry.name)
        if not (entry.is_dir() and m):
            raise ValueError(f"unexpected entry in {pose_dir}: {entry.name}")
        folders[int(m.group(1))] = entry
    by_number = {n: cam for cam, n in camera_numbers.items()}
    if set(folders) != set(by_number):
        raise ValueError(f"{pose_dir}: v1 cameras GP{sorted(folders)}, adapter record has GP{sorted(by_number)}")
    return {by_number[n]: folder for n, folder in folders.items()}


def read_v1_camera(folder, n_keypoints):
    """v1 poses of one camera, per frame.

    returns : list over frames of (keypoints float (P, K, 2), scores float (P, K)) with P the
              persons in the file (placeholders included), and the frame count
    """
    files = {}
    for path in folder.iterdir():
        m = V1_FILE.match(path.name)
        if not m:
            raise ValueError(f"unexpected file in {folder}: {path.name}")
        files[int(m.group("frame"))] = path
    n = len(files)
    if sorted(files) != list(range(n)):
        raise ValueError(f"{folder}: frame numbers are not 0..{n - 1}")
    frames = []
    for f in range(n):
        people = load_json(files[f])["people"]
        kp = np.full((len(people), n_keypoints, 2), np.nan)
        sc = np.full((len(people), n_keypoints), np.nan)
        for p, person in enumerate(people):
            values = np.array(person["pose_keypoints_2d"], dtype=float)
            if values.size != 3 * n_keypoints:
                raise ValueError(f"{files[f]}: person {p} has {values.size} values, expected {3 * n_keypoints}")
            values = values.reshape(n_keypoints, 3)
            kp[p], sc[p] = values[:, :2], values[:, 2]
        frames.append((kp, sc))
    return frames


# ---------------------------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------------------------

def v1_valid(keypoints, scores):
    """bool (P, K): v1 keypoint finite with score > 0."""
    return np.isfinite(keypoints).all(axis=-1) & np.isfinite(scores) & (scores > 0)


def pair_costs(kp_v1, valid_v1, kp_v2, valid_v2):
    """Mean keypoint distance (px) for every v1 x v2 pair, over keypoints valid in both.

    kp_v1 (A, K, 2), valid_v1 (A, K), kp_v2 (B, K, 2), valid_v2 (B, K)
    returns : cost float (A, B), inf where no keypoint is valid in both; common int (A, B)
    """
    d = np.linalg.norm(kp_v1[:, None] - kp_v2[None], axis=-1)        # (A, B, K)
    both = valid_v1[:, None] & valid_v2[None]                         # (A, B, K)
    common = both.sum(axis=-1)
    with np.errstate(invalid="ignore"):
        cost = np.where(both, d, 0.0).sum(axis=-1) / common
    cost[common == 0] = np.inf
    return cost, common


def match(cost):
    """Hungarian matching; returns list of (v1 index, v2 index) with cost <= MATCH_THRESHOLD_PX."""
    if cost.size == 0:
        return []
    finite = np.where(np.isfinite(cost), cost, 1e12)
    rows, cols = linear_sum_assignment(finite)
    return [(int(a), int(b)) for a, b in zip(rows, cols) if cost[a, b] <= MATCH_THRESHOLD_PX]


def pose2sim_kept(keypoints, scores, image_size):
    """Which v2 detections Pose2Sim's post-processing would keep (ours, re-implemented to explain
    unmatched v2 detections; Pose2Sim poseEstimation.py:361-373, common.py:1408 bbox_xyxy_compute,
    rtmlib object_detection/post_processings.py:4 nms).

    keypoints : float (n, K, 2) pixels (NaN where the pose2d stage masked a score <= 0)
    scores    : float (n, K)
    returns   : (below, suppressed) bool (n,): mean score <= POSE2SIM_MEAN_SCORE, or removed by NMS
    """
    n = len(scores)
    mean = scores.mean(axis=1) if n else np.zeros(0)
    below = mean <= POSE2SIM_MEAN_SCORE
    suppressed = np.zeros(n, dtype=bool)
    candidates = np.flatnonzero(~below)
    if len(candidates) > 1:
        W, H = image_size
        kp = keypoints[candidates]
        boxes = np.stack([np.clip(np.nanmin(kp[..., 0], axis=1), 0, W), np.clip(np.nanmin(kp[..., 1], axis=1), 0, H),
                          np.clip(np.nanmax(kp[..., 0], axis=1), 0, W), np.clip(np.nanmax(kp[..., 1], axis=1), 0, H)], 1)
        areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
        order = mean[candidates].argsort()[::-1]
        kept = []
        while order.size > 0:
            i = order[0]
            kept.append(i)
            w = np.maximum(0.0, np.minimum(boxes[i, 2], boxes[order[1:], 2]) - np.maximum(boxes[i, 0], boxes[order[1:], 0]) + 1)
            h = np.maximum(0.0, np.minimum(boxes[i, 3], boxes[order[1:], 3]) - np.maximum(boxes[i, 1], boxes[order[1:], 1]) + 1)
            overlap = w * h / (areas[i] + areas[order[1:]] - w * h)
            order = order[1:][overlap <= POSE2SIM_NMS_IOU]
        suppressed[candidates] = True
        suppressed[candidates[kept]] = False
    return below, suppressed


def extent_fraction(keypoints, valid, image_size):
    """Width and height spanned by the valid keypoints, as fractions of the image size."""
    pts = keypoints[valid]
    if len(pts) == 0:
        return 0.0, 0.0
    W, H = image_size
    span = pts.max(axis=0) - pts.min(axis=0)
    return float(span[0] / W), float(span[1] / H)


# ---------------------------------------------------------------------------------------------
# One camera
# ---------------------------------------------------------------------------------------------

def compare_camera(cam, v1_frames, detection_interval, keypoint_names, fallback_labels):
    """Match every frame of one camera; returns (pair rows, unmatched rows, stats, keypoint rows).

    fallback_labels : {(frame, v1 slot): "fallback" | "other"} from the fallback check
    """
    F = len(v1_frames)
    W, H = cam.image_size
    pair_rows, unmatched_rows = [], []
    distances, dxy, score_diffs, distances_high = [], [], [], []
    kpt_dist = [[] for _ in keypoint_names]
    kpt_dxy = [[] for _ in keypoint_names]
    counts = dict(v1_detections=0, v1_placeholders=0, v2_detections=0, matched=0, unmatched_v2=0,
                  unmatched_v2_low_score=0, unmatched_v2_nms=0, unmatched_v2_other=0,
                  matched_v2_pose2sim_would_drop=0,
                  unmatched_v1_fallback=0, unmatched_v1_other=0, unmatched_v1_unchecked=0,
                  v1_frames_with_detection=0,
                  v2_frames_with_detection=0)
    for f in range(F):
        kp1_all, sc1_all = v1_frames[f]
        valid1_all = v1_valid(kp1_all, sc1_all)
        is_det = valid1_all.any(axis=1)
        counts["v1_placeholders"] += int((~is_det).sum())
        slots1 = np.flatnonzero(is_det)
        kp1, sc1, valid1 = kp1_all[slots1], sc1_all[slots1], valid1_all[slots1]

        n2 = int(cam.n_detections[f])
        kp2 = cam.keypoints[f, :n2].astype(float)
        sc2 = cam.keypoint_scores[f, :n2].astype(float)
        valid2 = np.isfinite(kp2).all(axis=-1)
        src2 = cam.bbox_source[f, :n2]

        counts["v1_detections"] += len(slots1)
        counts["v2_detections"] += n2
        counts["v1_frames_with_detection"] += int(len(slots1) > 0)
        counts["v2_frames_with_detection"] += int(n2 > 0)

        cost, common = pair_costs(kp1, valid1, kp2, valid2)
        pairs = match(cost)
        counts["matched"] += len(pairs)
        detection_frame = int(f % detection_interval == 0)
        base = dict(frame=f, is_detection_frame=detection_frame, n_v1=len(slots1), n_v2=n2, n_matched=len(pairs))
        for a, b in pairs:
            both = valid1[a] & valid2[b]
            diff = kp2[b] - kp1[a]                                    # (K, 2), v2 - v1
            d = np.linalg.norm(diff, axis=-1)
            distances.append(d[both])
            distances_high.append(d[both & (sc1[a] >= HIGH_SCORE) & (sc2[b] >= HIGH_SCORE)])
            dxy.append(diff[both])
            score_diffs.append(sc2[b][both] - sc1[a][both])
            for k in np.flatnonzero(both):
                kpt_dist[k].append(d[k])
                kpt_dxy[k].append(diff[k])
            pair_rows.append(dict(base, v1_slot=int(slots1[a]), v2_slot=b, v2_bbox_source=int(src2[b]),
                                  n_kpts_compared=int(both.sum()), mean_kpt_dist_px=float(cost[a, b]),
                                  max_kpt_dist_px=float(d[both].max()), mean_dx_px=float(diff[both, 0].mean()),
                                  mean_dy_px=float(diff[both, 1].mean()),
                                  mean_score_diff=float((sc2[b][both] - sc1[a][both]).mean())))
        if not pairs:
            pair_rows.append(dict(base))

        matched1 = {a for a, _ in pairs}
        matched2 = {b for _, b in pairs}
        for a in range(len(slots1)):
            if a in matched1:
                continue
            fx, fy = extent_fraction(kp1[a], valid1[a], (W, H))
            candidate = n2 == 0
            cls = fallback_labels.get((f, int(slots1[a])), "unchecked") if candidate else "other"
            counts[f"unmatched_v1_{cls}"] += 1
            nearest = float(cost[a].min()) if n2 else np.nan
            unmatched_rows.append(dict(side="v1", frame=f, is_detection_frame=detection_frame,
                                       frame_mod_interval=f % detection_interval, slot=int(slots1[a]),
                                       cls=cls, fallback_candidate=int(candidate), n_v1=len(slots1), n_v2=n2,
                                       extent_w=fx, extent_h=fy, mean_score=float(np.nanmean(sc1[a])),
                                       n_valid=int(valid1[a].sum()), nearest_other_px=nearest))
        below, suppressed = pose2sim_kept(kp2, sc2, (W, H))
        for b in range(n2):
            if b in matched2:
                counts["matched_v2_pose2sim_would_drop"] += int(below[b] or suppressed[b])
                continue
            counts["unmatched_v2"] += 1
            cls = "low_score" if below[b] else "nms" if suppressed[b] else "other"
            counts[f"unmatched_v2_{cls}"] += 1
            fx, fy = extent_fraction(kp2[b], valid2[b], (W, H))
            nearest = float(cost[:, b].min()) if len(slots1) else np.nan
            unmatched_rows.append(dict(side="v2", frame=f, is_detection_frame=detection_frame,
                                       frame_mod_interval=f % detection_interval, slot=b, cls=cls,
                                       bbox_source=int(src2[b]), n_v1=len(slots1), n_v2=n2,
                                       extent_w=fx, extent_h=fy, mean_score=float(np.nanmean(sc2[b])),
                                       n_valid=int(valid2[b].sum()), nearest_other_px=nearest))

    d = np.concatenate(distances) if distances else np.zeros(0)
    xy = np.concatenate(dxy) if dxy else np.zeros((0, 2))
    s = np.concatenate(score_diffs) if score_diffs else np.zeros(0)
    dh = np.concatenate(distances_high) if distances_high else np.zeros(0)
    stats = dict(counts, frames=F, keypoints_compared=int(d.size), keypoints_compared_high=int(dh.size))
    if dh.size:
        stats.update(median_high_px=float(np.median(dh)), p95_high_px=float(np.percentile(dh, 95)),
                     max_high_px=float(dh.max()))
    if d.size:
        stats.update(median_px=float(np.median(d)), p95_px=float(np.percentile(d, 95)), max_px=float(d.max()),
                     mean_dx_px=float(xy[:, 0].mean()), mean_dy_px=float(xy[:, 1].mean()),
                     median_dx_px=float(np.median(xy[:, 0])), median_dy_px=float(np.median(xy[:, 1])),
                     mean_score_diff=float(s.mean()), mean_abs_score_diff=float(np.abs(s).mean()))
    keypoint_rows = []
    for k, name in enumerate(keypoint_names):
        if kpt_dist[k]:
            dk, xyk = np.array(kpt_dist[k]), np.array(kpt_dxy[k])
            keypoint_rows.append(dict(keypoint=name, n=len(dk), median_px=float(np.median(dk)),
                                      p95_px=float(np.percentile(dk, 95)), max_px=float(dk.max()),
                                      mean_dx_px=float(xyk[:, 0].mean()), mean_dy_px=float(xyk[:, 1].mean())))
    return pair_rows, unmatched_rows, stats, keypoint_rows


def plot_camera(path, pair_rows, title):
    rows = [r for r in pair_rows if "mean_kpt_dist_px" in r]
    fig, ax = plt.subplots(figsize=(10, 4))
    for source, colour, label in ((1, "tab:blue", "v2 box from detector"), (0, "tab:orange", "v2 box propagated")):
        sel = [r for r in rows if r["v2_bbox_source"] == source]
        ax.scatter([r["frame"] for r in sel], [r["mean_kpt_dist_px"] for r in sel], s=4, c=colour, label=label)
    ax.axhline(1.0, color="grey", lw=0.8, ls="--", label="1 px")
    ax.set_xlabel("frame")
    ax.set_ylabel("mean keypoint distance, matched pair (px)")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def read_fallback_labels(path):
    """{camera: {(frame, v1 slot): label}} from a fallback check CSV; {} if it does not exist."""
    labels = {}
    if path.exists():
        for row in csv.DictReader(open(path, encoding="utf-8")):
            labels.setdefault(row["camera"], {})[(int(row["frame"]), int(row["v1_slot"]))] = row["label"]
    return labels


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------------------------
# One trial, and the summaries
# ---------------------------------------------------------------------------------------------

SUMMARY_COLUMNS = [
    ("camera", "camera"), ("frames", "frames"),
    ("v1_frames_with_detection", "frames w/ det v1"), ("v2_frames_with_detection", "frames w/ det v2"),
    ("v1_detections", "det v1"), ("v2_detections", "det v2"), ("matched", "matched"),
    ("median_px", "median px"), ("p95_px", "p95 px"), ("max_px", "max px"),
    ("median_high_px", "median px s>=0.5"), ("p95_high_px", "p95 px s>=0.5"), ("max_high_px", "max px s>=0.5"),
    ("mean_dx_px", "mean dx"), ("mean_dy_px", "mean dy"), ("mean_score_diff", "score diff"),
    ("unmatched_v2", "unmatched v2"), ("unmatched_v2_low_score", "unm. v2 mean<=0.5"),
    ("unmatched_v2_nms", "unm. v2 NMS"), ("unmatched_v2_other", "unm. v2 other"),
    ("unmatched_v1_fallback", "unm. v1 fallback"),
    ("unmatched_v1_other", "unm. v1 other"), ("unmatched_v1_unchecked", "unm. v1 unchecked"), ("v1_placeholders", "v1 NaN persons"),
    ("throughput_fps", "fps"),
]


def fmt(value):
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 100 else f"{value:.1f}"
    return "" if value is None else str(value)


def markdown_table(rows, trial_column=False):
    cols = ([("trial", "trial")] if trial_column else []) + SUMMARY_COLUMNS
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(k)) for k, _ in cols) + " |")
    return "\n".join(lines)


def compare_trial(regression_dir, index, trial, v1_root, run_id, out_dir):
    entry = index["trials"][trial]
    trial_dir = regression_dir / trial
    record = load_json(trial_dir / "adapter_record.json")
    run_dir = trial_dir / "runs" / run_id
    run = read_run_record(run_dir / "records" / "pose2d.json")
    if run.status != "completed":
        raise ValueError(f"{trial}: run {run_id} status {run.status}")
    detection_interval = run.parameters["detection_interval"]["value"]
    pose2d = read_pose2d(run_dir / "pose2d.h5")
    K = len(pose2d.keypoint_names)

    processed = v1_processed_dir(index, entry, v1_root)
    settings = v1_pose_settings(processed)
    label = setting_label(settings, detection_interval)
    numbers = {cam_id: cam["v1_camera_number"] for cam_id, cam in record["cameras"].items()}
    folders = v1_camera_folders(processed / "pose", trial, numbers)
    if set(folders) != set(pose2d.cameras):
        raise ValueError(f"{trial}: v1 cameras {sorted(folders)}, pose2d.h5 cameras {sorted(pose2d.cameras)}")

    trial_out = out_dir / trial
    trial_out.mkdir(parents=True, exist_ok=True)
    labels = read_fallback_labels(trial_out / FALLBACK_LABELS_FILE)
    summary_rows, keypoint_rows = [], []
    for cam_id in sorted(pose2d.cameras):
        cam = pose2d.cameras[cam_id]
        v1_frames = read_v1_camera(folders[cam_id], K)
        F2 = len(cam.n_detections)
        exact = record["cameras"][cam_id].get("frame_count_exact")
        if len(v1_frames) != F2 or (exact is not None and exact != F2):
            raise ValueError(f"{trial} {cam_id}: frame counts differ: v1 JSON {len(v1_frames)}, "
                             f"pose2d.h5 {F2}, adapter frame_count_exact {exact}")
        pair_rows, unmatched_rows, stats, kp_rows = compare_camera(cam, v1_frames, detection_interval,
                                                                   pose2d.keypoint_names, labels.get(cam_id, {}))
        write_csv(trial_out / f"{cam_id}.csv", pair_rows)
        write_csv(trial_out / f"{cam_id}_unmatched.csv", unmatched_rows or [dict(side="", frame="")])
        plot_camera(trial_out / f"{cam_id}_distance.png", pair_rows,
                    f"{trial} {cam_id}: v2 ({run_id}) vs v1, matched pairs" + (f" [{label}]" if label else ""))
        stats = dict(camera=cam_id, **stats, throughput_fps=run.qa[cam_id]["throughput_fps"])
        summary_rows.append(stats)
        keypoint_rows += [dict(camera=cam_id, **r) for r in kp_rows]
        print(f"{trial} {cam_id}: frames {F2}, det v1 {stats['v1_detections']} v2 {stats['v2_detections']}, "
              f"matched {stats['matched']}, median {fmt(stats.get('median_px'))} px, "
              f"p95 {fmt(stats.get('p95_px'))}, max {fmt(stats.get('max_px'))} | score>={HIGH_SCORE}: median "
              f"{fmt(stats.get('median_high_px'))} p95 {fmt(stats.get('p95_high_px'))} max "
              f"{fmt(stats.get('max_high_px'))}, unmatched v2 "
              f"{stats['unmatched_v2']} (low score {stats['unmatched_v2_low_score']}, nms "
              f"{stats['unmatched_v2_nms']}, other {stats['unmatched_v2_other']}; matched but filtered "
              f"{stats['matched_v2_pose2sim_would_drop']}), v1 fallback {stats['unmatched_v1_fallback']} "
              f"other {stats['unmatched_v1_other']} unchecked {stats['unmatched_v1_unchecked']}")
    write_csv(trial_out / "summary.csv", summary_rows)
    write_csv(trial_out / "keypoints.csv", keypoint_rows)
    differing = {k: v for k, v in settings.items()}
    text = [f"# {trial}: pose2d run {run_id} vs v1", "",
            f"- v1 output: {processed / 'pose'}",
            f"- v1 [pose] mode {settings.get('mode')!r}, det_frequency {settings.get('det_frequency')}; "
            f"pose2d detection_interval {detection_interval}",
            f"- comparison: {label or 'same models and detection interval'}",
            f"- pose2d run duration {run.duration_s:.1f} s, workers {run.execution.get('workers')}",
            f"- match threshold {MATCH_THRESHOLD_PX} px; fallback labels from "
            f"{FALLBACK_LABELS_FILE if labels else 'none (candidates unchecked)'}", "",
            markdown_table(summary_rows), ""]
    (trial_out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    return dict(trial=trial, label=label, rows=summary_rows, duration_s=run.duration_s, settings=differing)


def write_overall(out_dir, results, run_id):
    same = [r for r in results if r["label"] is None]
    other = [r for r in results if r["label"] is not None]
    lines = [f"# pose2d run {run_id} vs v1: all trials", "",
             f"Match threshold {MATCH_THRESHOLD_PX} px (this tool only). Whole-image fallback = unmatched v1 "
             "detection on a frame where v2 has none, reproduced by rerunning RTMPose on the whole image "
             f"({FALLBACK_LABELS_FILE}). Unmatched v2 classes follow a re-implementation of Pose2Sim's "
             "post-processing (mean score > 0.5, pose NMS 0.45). Distances are per keypoint, over keypoints "
             "valid in both; dx, dy = v2 - v1 (px).", "",
             "## Same models and detection interval as v1", ""]
    lines.append(markdown_table([dict(trial=r["trial"], **row) for r in same for row in r["rows"]], True))
    lines += ["", "Trial runtimes (s): " + ", ".join(f"{r['trial']} {r['duration_s']:.1f}" for r in results), ""]
    for r in other:
        lines += [f"## {r['trial']}: {r['label']}", "",
                  "No parity conclusions: matched pairs and detection counts only.", "",
                  markdown_table([dict(trial=r["trial"], **row) for row in r["rows"]], True), ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regression-dir", required=True, type=Path)
    parser.add_argument("--v1-root", required=True, type=Path, help="local copy of v1_source")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", required=True, type=Path, help="output folder, e.g. <compare dir>/pose2d_v1_vs_v2")
    parser.add_argument("--trials", nargs="+")
    args = parser.parse_args(argv)
    regression_dir = args.regression_dir.resolve()
    index = load_json(regression_dir / "regression_index.json")
    trials = args.trials or list(index["trials"])
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [compare_trial(regression_dir, index, t, args.v1_root.resolve(), args.run_id, out_dir) for t in trials]
    if args.trials is None:
        write_overall(out_dir, results, args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
