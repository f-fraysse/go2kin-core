"""The synthetic run folder of the ids and pose3d stage tests, with known answers.

Scene: two people walking in front of the four synthetic cameras (tests/methods/synthetic_cameras.py),
rendered exactly through the forward camera model, at 50 fps. cam02 starts 2 frames before the
reference cam01 (offset +0.04 s), cam03 starts 3 frames after it (offset -0.06 s), and the
cameras have different frame counts, so the common timeline has frames where a camera has no
frame at both ends. cam01 also holds a duplicate of person A in every frame.
"""

import numpy as np

from go2kin_core.formats.calibration import Calibration, Camera, rotation_vector_from_matrix, write_calibration
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.model_facts import ModelFacts
from go2kin_core.formats.pose2d_formats import Pose2d, Pose2dCamera, write_pose2d
from go2kin_core.formats.run_record import RunRecord, write_run_record
from go2kin_core.methods.boxes import box_from_keypoints
from tests.methods.synthetic_cameras import IMAGE_SIZE, square_cameras, world_to_pixels
from tests.methods.synthetic_scene import K_KEYPOINTS, person

FPS = 50.0
CAMERAS = ["cam01", "cam02", "cam03", "cam04"]
OFFSETS_S = {"cam01": 0.0, "cam02": 0.04, "cam03": -0.06, "cam04": 0.0}
SHIFTS = {"cam01": 0, "cam02": 2, "cam03": -3, "cam04": 0}       # round(offset * fps)
N_FRAMES = {"cam01": 20, "cam02": 22, "cam03": 18, "cam04": 20}
F_COMMON = 21                                                    # max(n - shift): cam03, 18 + 3
NAMES = [f"k{i}" for i in range(K_KEYPOINTS)]
ASSOCIATION_NAMES = NAMES[2:]                                    # the 12 limb joints of the synthetic body
POSE_SHA256 = "2" * 64
# Slot of person A and B in each camera (cam02 and cam04 list B first); cam01 slot 2 is A's duplicate.
SLOTS = {"cam01": (0, 1), "cam02": (1, 0), "cam03": (0, 1), "cam04": (1, 0)}


def people_at(common_frame):
    """3D joints (2, K, 3) of person A and B at a common frame (may be outside the timeline)."""
    t = common_frame / FPS
    return np.stack([person(-1.0 + 0.8 * t, -0.6), person(1.0 - 0.8 * t, 0.6, yaw_deg=180.0)])


def fake_find_facts(sha256, names=ASSOCIATION_NAMES):
    if sha256 != POSE_SHA256:
        raise ValueError(f"no model facts file for a model with SHA-256 {sha256}: unknown model file")
    return ModelFacts(name="fake pose", role="pose", url="https://example.org/pose.zip", file="pose.onnx",
                      sha256=POSE_SHA256, input_size=(64, 64), inputs=[], outputs=[], facts_file="pose.json",
                      data={"association_keypoints": {"value": list(names), "source": "tests"}})


def make_pose2d(fps=None):
    """Pose2d of the scene; fps: optional camera ID -> frame rate override."""
    K, dist, _, _, P = square_cameras()
    cameras = {}
    for c, cam_id in enumerate(CAMERAS):
        n = N_FRAMES[cam_id]
        D = 3 if cam_id == "cam01" else 2
        keypoints = np.full((n, D, K_KEYPOINTS, 2), np.nan, dtype=np.float32)
        scores = np.full((n, D, K_KEYPOINTS), np.nan, dtype=np.float32)
        for g in range(n):                                       # the camera's own frame g
            pixels = world_to_pixels(people_at(g - SHIFTS[cam_id]), K[c:c + 1], dist[c:c + 1], P[c:c + 1])[0]
            a, b = SLOTS[cam_id]
            keypoints[g, a], keypoints[g, b] = pixels[0], pixels[1]
            scores[g, :2] = 0.9
            if cam_id == "cam01":                                # A detected twice, 1.5 px off, lower score
                keypoints[g, 2] = pixels[0] + 1.5
                scores[g, 2] = 0.8
        filled = ~np.isnan(scores[:, :, 0])
        boxes = np.full((n, D, 4), np.nan, dtype=np.float32)
        boxes[filled] = box_from_keypoints(keypoints[filled].astype(np.float64), 1.25)
        cameras[cam_id] = Pose2dCamera(
            n_detections=filled.sum(axis=1).astype(np.int32), keypoints=keypoints, keypoint_scores=scores,
            bboxes=boxes, bbox_scores=np.full((n, D), np.nan, dtype=np.float32),
            bbox_source=np.where(filled, 1, -1).astype(np.int8), image_size=IMAGE_SIZE,
            fps=(fps or {}).get(cam_id, FPS), video_sha256=f"{c + 1}" * 64, video_file=f"trial_{cam_id}.mp4")
    return Pose2d(keypoint_set="SYNTH_14", keypoint_names=list(NAMES), cameras=cameras)


def write_pose2d_and_record(run, pose2d):
    """pose2d.h5 and a records/pose2d.json describing it, naming the fake pose model."""
    (run / "records").mkdir(parents=True, exist_ok=True)
    write_pose2d(run / "pose2d.h5", pose2d)
    record = RunRecord(stage="pose2d", spec_version="0.1", run_id=run.name, status="completed",
                       started_at="2026-12-11T10:00:00+10:30", finished_at="2026-12-11T10:00:00+10:30",
                       duration_s=0.0, inputs={}, parameters={}, fingerprint="sha256:" + "0" * 64,
                       outputs={"pose2d": {"file": "pose2d.h5", "sha256": sha256_file(run / "pose2d.h5")}},
                       models={"pose": {"facts_file": "pose.json", "sha256": POSE_SHA256}})
    write_run_record(run / "records" / "pose2d.json", record)


def make_calibration(path, cameras=CAMERAS, translation_shift=0.0):
    K, dist, R, t, _ = square_cameras()
    write_calibration(path, Calibration(cameras={
        cam_id: Camera(size=IMAGE_SIZE, model="brown_conrady", matrix=K[c], distortions=dist[c],
                       estimated_coefficients=["k1", "k2", "p1", "p2", "k3"], rotation=rotation_vector_from_matrix(R[c]),
                       translation=t[c] + translation_shift)
        for c, cam_id in enumerate(CAMERAS) if cam_id in cameras}, created_by="tests",
        created_at="2026-12-11T10:00:00+10:30"))
    return path
