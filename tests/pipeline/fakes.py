"""Fake models for the pose2d tests: no model file, no GPU, no network.

Module-level, so that spawned worker processes can import them.
"""

from pathlib import Path

import numpy as np

from go2kin_core.formats.model_facts import ModelFacts

K = 3
NAMES = ["a", "b", "c"]
LOW_SCORE_KEYPOINT = 1      # this keypoint gets score 0 and an invented raw location
INVENTED_OFFSET = -100.0    # raw location of the low-score keypoint, relative to the box's x1, y1


def fake_pose(frame, boxes):
    """Keypoints along the box diagonal; keypoint 1 has score 0 and an invented location off the box."""
    boxes = np.asarray(boxes, dtype=np.float64)
    t = np.linspace(0.0, 1.0, K)[None, :, None]                                   # (1, K, 1)
    keypoints = boxes[:, None, :2] + t * (boxes[:, None, 2:] - boxes[:, None, :2])  # (n, K, 2)
    keypoints[:, LOW_SCORE_KEYPOINT] = boxes[:, :2] + INVENTED_OFFSET
    scores = np.full((len(boxes), K), 0.9)
    scores[:, LOW_SCORE_KEYPOINT] = 0.0
    return keypoints, scores


def frame_index(frame):
    """Index of a frame of tests' tiny videos: pixel value (i * 20) % 256, after lossy coding."""
    return int(round(float(np.mean(frame)) / 20.0))


def fake_detector(frame):
    """Frames 0, 3, 6, ... (index % 3 == 0): two boxes; 1, 4, 7: one box; 2, 5, 8: none."""
    i = frame_index(frame)
    all_boxes = np.array([[10.0 + i, 12.0, 30.0 + i, 40.0], [2.0, 3.0, 9.0, 20.0]], dtype=np.float32)
    return all_boxes[: (2, 1, 0)[i % 3]]


def failing_detector(frame):
    raise RuntimeError("detector exploded")


class FakeSession:
    def __init__(self, providers):
        self._providers = providers

    def get_providers(self):
        return list(self._providers)


def fake_facts(role):
    sha256 = ("1" if role == "detector" else "2") * 64
    data = {"role": role, "sha256": sha256}       # what a pose2d record's models block needs for the ids stage
    if role == "pose":
        data.update(keypoint_set="FAKE_3", keypoint_names={"value": list(NAMES), "source": "tests"},
                    association_keypoints={"value": list(NAMES), "source": "tests"})
    return ModelFacts(name=f"fake {role}", role=role, url=f"https://example.org/{role}.zip",
                      file=f"{role}.onnx", sha256=sha256,
                      input_size=(64, 64), inputs=[], outputs=[], data=data, facts_file=f"{role}.json")


def fake_find_facts(sha256):
    """Stands in for find_model_facts in the ids stage: the facts of the fake pose model."""
    facts = fake_facts("pose")
    if sha256 != facts.sha256:
        raise ValueError(f"no model facts file for a model with SHA-256 {sha256}: unknown model file")
    return facts


def fake_resolve(url, role):
    return Path(f"C:/fake/{role}.onnx"), fake_facts(role)


def fake_build(path, facts, device):
    """Stands in for build_model in worker processes."""
    model = fake_detector if facts.role == "detector" else fake_pose
    return model, ["CPUExecutionProvider"]


def fake_build_failing_detector(path, facts, device):
    model = failing_detector if facts.role == "detector" else fake_pose
    return model, ["CPUExecutionProvider"]


class Recorder:
    """Detector and pose model fakes that record their calls; frame i is a (4, 4, 3) image filled with i."""

    def __init__(self, boxes_per_frame):
        self.boxes_per_frame = boxes_per_frame  # frame index -> list of boxes the detector returns
        self.detector_frames = []
        self.pose_calls = []                    # (frame index, boxes)
        self.pose_outputs = {}                  # frame index -> raw keypoints returned

    def detector(self, frame):
        i = int(frame[0, 0, 0])
        self.detector_frames.append(i)
        return np.array(self.boxes_per_frame.get(i, []), dtype=np.float32).reshape(-1, 4)

    def pose(self, frame, boxes):
        i = int(frame[0, 0, 0])
        assert len(boxes) > 0, "pose model called with no box"
        self.pose_calls.append((i, np.array(boxes)))
        keypoints, scores = fake_pose(frame, boxes)
        self.pose_outputs[i] = keypoints
        return keypoints, scores


def frames(n):
    return (np.full((4, 4, 3), i, dtype=np.uint8) for i in range(n))


TWO_BOXES = [[10, 10, 50, 90], [100, 20, 140, 60]]
# The image (W, H, pixels) the Recorder's boxes are drawn in: its frames are 4 x 4 stand-ins, read only for their
# index, so estimate_poses is given this size for its box rule.
RECORDER_IMAGE_SIZE = (200, 200)
