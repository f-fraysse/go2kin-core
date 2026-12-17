"""The ik stage on synthetic run folders with known answers. These tests run OpenSim (in child processes).

The known answer: the 9e synthetic person's model (everything enlarged by 1.1), posed by a test-only child
(tests/pipeline/opensim_jobs.py:pose) at chosen coordinates along a walk; the model's IK keypoints in those
poses are the stage's pose3d_filt.h5. The stage must find the coordinates and body poses back.
"""

import dataclasses
import functools
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ik_formats import read_ik, read_ik_mot
from go2kin_core.formats.ik_scale_formats import MODEL_FILE, RECORD_FILE as SCALE_RECORD
from go2kin_core.formats.pose3d_filt_formats import Pose3dFilt, write_pose3d_filt
from go2kin_core.formats.run_record import RunRecord, read_run_record, write_run_record
from go2kin_core.methods.ik_methods import segment_pose_to_world
from go2kin_core.methods.ik_scale_methods import opensim_to_world
from go2kin_core.pipeline import config as config_module
from go2kin_core.pipeline import ik_stage
from go2kin_core.pipeline.fingerprint import fingerprint
from go2kin_core.pipeline.ik_scale_step import ik_scale_model
from go2kin_core.pipeline.ik_stage import (
    CHILD_TIMEOUT_RULE,
    fixed_values,
    ik_fingerprint,
    ik_match_models,
    ik_parameters,
    ik_run,
    ik_run_fingerprint,
)
from go2kin_core.pipeline.opensim_child import run_opensim_child
from go2kin_core.pipeline.runner import STAGES, Stage, _process_trial, _seed_run
from tests.pipeline.test_ik_scale_step import (  # noqa: F401  (fixtures)
    FPS,
    binding,
    keypoint_names,
    make_run,
    model_points,
    standing_points,
)

REPO = Path(__file__).resolve().parents[2]
POSE_JOB = "tests.pipeline.opensim_jobs:pose"
N_WALK = 40                       # frames of the known answer, at FPS
N_SHORT = 12                      # frames of the smaller cases (the walk's first ones)
# What the method delivers, with about twice the margin measured on Windows (Francois, 17 Dec 2026; the prompt's
# 0.5 degrees and 1 mm are not reached at accuracy 1e-5: see test_known_answer_coordinates_and_body_poses).
BODY_TOL_M, BODY_TOL_DEG = 3e-3, 2.0
FIT_TOL_M = 2e-3
COORDINATE_TOL_DEG, COORDINATE_TOL_M = 2.0, 3e-3
GIMBAL_BAND_DEG = 30.0            # arm_flex and arm_rot are not compared where |arm_add| is this close to 90 deg
IK = STAGES[4]


@pytest.fixture(scope="module", autouse=True)
def jobs_importable():
    """The pose child imports tests.pipeline.opensim_jobs from the repository root."""
    patch = pytest.MonkeyPatch()
    patch.setenv("PYTHONPATH", str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    yield
    patch.undo()


def scaled_model(root, model_points, names, scale):
    """ik_scale_model on the 9e standing person enlarged by `scale`: returns the model folder."""
    run = make_run(root / "standing", names, *standing_points(model_points, names, scale=scale))
    ik_scale_model(run, 0, (0, 19), root / "model")
    return root / "model"


@pytest.fixture(scope="module")
def model(tmp_path_factory, model_points, keypoint_names):
    """The model of the known answer: everything enlarged by 1.1."""
    return scaled_model(tmp_path_factory.mktemp("model11"), model_points, keypoint_names, 1.1)


def walk(n):
    """n poses along a walk: coordinate name -> value (rad, m). Starts at the default pose; the pelvis goes
    round an arc of radius 1.5 m (5.2 m), heading 0 to 200 degrees; hips and knees flex; the right arm rises
    to 135 degrees of abduction; elbows at 40 degrees or more; lumbar_extension 0 (pro_sup stays locked)."""
    poses = []
    for i in range(n):
        t = i / (n - 1)
        heading = math.radians(200.0) * t
        s = math.sin(2 * math.pi * 2 * t)                   # two strides
        poses.append({
            "pelvis_rotation": heading, "pelvis_tx": 1.5 * math.sin(heading), "pelvis_tz": 1.5 * (1 - math.cos(heading)),
            "pelvis_tilt": 0.1 * s, "pelvis_list": 0.05 * math.sin(2 * math.pi * t),
            "hip_flexion_r": 0.5 * s, "hip_flexion_l": -0.5 * s,
            "hip_adduction_r": 0.1 * s, "hip_adduction_l": -0.05 * s,
            "hip_rotation_r": 0.15 * s, "hip_rotation_l": -0.1 * s,
            "knee_angle_r": 0.8 + 0.4 * s, "knee_angle_l": 0.8 - 0.4 * s,
            "ankle_angle_r": 0.25 * s, "ankle_angle_l": -0.25 * s,
            "lumbar_bending": 0.1 * s, "lumbar_rotation": 0.15 * math.sin(2 * math.pi * t),
            "arm_add_r": -math.radians(135.0) * t, "arm_flex_r": 0.3 * t, "arm_rot_r": 0.2 * t,
            "elbow_flex_r": 0.8 + 0.4 * t,
            "arm_flex_l": -0.4 * s, "arm_add_l": -0.2, "arm_rot_l": 0.1 * s, "elbow_flex_l": 1.0 + 0.3 * s,
        })
    return poses


def pose_model(model_folder, poses, markers, folder):
    """The test-only pose child: returns (report, arrays) in OpenSim ground."""
    folder.mkdir(parents=True)
    x = {name: entry["value"] for name, entry in fixed_values().items()}
    job = {"model": str(model_folder / MODEL_FILE), "unclamped": x["unclamped_coordinates"],
           "locked": x["locked_coordinates"], "poses": poses, "read_markers": list(markers)}
    report = run_opensim_child(POSE_JOB, "pose", folder, job, 600, "test")
    return report, {name: np.load(folder / f"{name}.npy") for name in ("coordinates", "rotations", "origins", "markers")}


@pytest.fixture(scope="module")
def truth(tmp_path_factory, model, binding):
    """The posed model: coordinate and body names, coordinates (N, C), body poses in the world (N, B, 4, 4),
    IK keypoints in the world (N, 20, 3)."""
    report, arrays = pose_model(model, walk(N_WALK), binding.ik_keypoints, tmp_path_factory.mktemp("pose") / "child")
    return {"coordinates": report["coordinates"], "bodies": report["bodies"], "q": arrays["coordinates"],
            "poses": segment_pose_to_world(arrays["rotations"], arrays["origins"]),
            "markers": opensim_to_world(arrays["markers"])}


def pose_points(truth, binding, names, frames, persons=1):
    """pose3d_filt arrays of the walk's frames for `persons` copies of the person (head keypoints missing).

    returns : float32 (F, P, K, 3), uint8 (F, P, K)
    """
    F, K = len(frames), len(names)
    points = np.full((F, persons, K, 3), np.nan)
    state = np.zeros((F, persons, K), np.uint8)
    for j, name in enumerate(binding.ik_keypoints):
        k = names.index(name)
        points[:, :, k] = truth["markers"][frames, j][:, None]
        state[:, :, k] = 1
    return points.astype(np.float32), state


def new_run(folder, names, points, state):
    return make_run(folder, names, points, state)


@pytest.fixture(scope="module")
def known(tmp_path_factory, truth, model, binding, keypoint_names):
    """ik_run on the walk. Returns (run folder, record)."""
    root = tmp_path_factory.mktemp("known")
    run = new_run(root / "run", keypoint_names, *pose_points(truth, binding, keypoint_names, np.arange(N_WALK)))
    binding_files = {p.name: sha256_file(p) for p in binding.folder.iterdir() if p.is_file()}
    model_files = {p.name: sha256_file(p) for p in model.iterdir()}
    cwd = os.getcwd()
    record = ik_run({}, run, None, models={0: model})
    assert os.getcwd() == cwd                                                   # never changed
    assert {p.name: sha256_file(p) for p in binding.folder.iterdir() if p.is_file()} == binding_files
    assert {p.name: sha256_file(p) for p in model.iterdir()} == model_files    # byte-unchanged, no opensim.log
    assert "opensim" not in sys.modules                                         # OpenSim ran in child processes only
    return run, record


def gimbal_frames(truth, side):
    """Frames where arm_add_<side> of the truth is within GIMBAL_BAND_DEG of +/-90 degrees: bool (N,)."""
    arm_add = np.degrees(truth["q"][:, truth["coordinates"].index(f"arm_add_{side}")])
    return np.abs(np.abs(arm_add) - 90.0) < GIMBAL_BAND_DEG


def largest_differences(ik, truth):
    """Largest difference over the frames, per coordinate (degrees, or mm for translations; arm_flex and arm_rot
    left out on their arm's gimbal frames) and per body (origin mm, orientation degrees)."""
    q = ik.coordinates[:, 0].astype(np.float64)
    coordinates = {}
    for c, (name, kind) in enumerate(zip(ik.coordinate_names, ik.coordinate_kinds)):
        d = np.abs(q[:, c] - truth["q"][:, c])                                          # (N,)
        if name.startswith(("arm_flex_", "arm_rot_")):
            d = d[~gimbal_frames(truth, name[-1])]
        coordinates[name] = d.max() * 1000.0 if kind == "translation" else math.degrees(d.max())
    poses = ik.segment_poses[:, 0].astype(np.float64)
    bodies = {}
    for b, name in enumerate(ik.body_names):
        origin = np.max(np.linalg.norm(poses[:, b, :3, 3] - truth["poses"][:, b, :3, 3], axis=-1))
        relative = np.einsum("nji,njk->nik", poses[:, b, :3, :3], truth["poses"][:, b, :3, :3])   # R^T R_true
        cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
        bodies[name] = (origin * 1000.0, math.degrees(np.max(np.arccos(cosine))))
    return coordinates, bodies


# --- the known answer -------------------------------------------------------------------------------------

def test_known_answer_coordinates_and_body_poses(known, truth):
    """The stage finds the posed model back, to what the method delivers.

    The prompt asked for 0.5 degrees and 1 mm. At accuracy 1e-5 the solver stops at a fit of about 0.8 mm,
    which leaves about 1 degree in weakly constrained directions (hip rotation, pelvis heading, lumbar
    rotation; 0.4 degrees already on the first frame of a person standing still). And near arm_add = +/-90
    degrees the flex-add-rot sequence of the shoulder determines only the combination of arm_flex and arm_rot
    (3.5 degrees measured on the walk); the humerus pose covers the arm there. So (Francois, 17 Dec 2026),
    with about twice the measured margin: body poses within 3 mm and 2 degrees (the main assertion: the
    unambiguous record), fit under 2 mm on every frame, coordinates within 2 degrees and 3 mm except arm_flex
    and arm_rot on their arm's gimbal frames. The measured largest differences are printed (pytest -s).
    """
    run, record = known
    ik = read_ik(run / "ik.h5")
    assert ik.coordinate_names == truth["coordinates"] and ik.body_names == truth["bodies"]
    assert ik.solved.all()
    assert gimbal_frames(truth, "r").any()                    # the right arm does pass the gimbal lock
    coordinates, bodies = largest_differences(ik, truth)
    print("\nlargest difference per coordinate (deg, or mm for translations):")
    for name, d in coordinates.items():
        print(f"  {name:20s} {d:.2e}")
    print("largest difference per body (origin mm, orientation deg):")
    for name, (dp, dr) in bodies.items():
        print(f"  {name:12s} {dp:.2e} {dr:.2e}")
    print("fit error (m):", record.qa["persons"][0]["fit_error_m"])
    for name, (dp, dr) in bodies.items():
        assert dp < BODY_TOL_M * 1000.0 and dr < BODY_TOL_DEG, name
    assert record.qa["persons"][0]["fit_error_m"]["max"] < FIT_TOL_M
    for (name, d), kind in zip(coordinates.items(), ik.coordinate_kinds):
        assert d < (COORDINATE_TOL_M * 1000.0 if kind == "translation" else COORDINATE_TOL_DEG), name


def test_known_answer_the_walk_is_what_was_asked(known, truth):
    run, _ = known
    ik = read_ik(run / "ik.h5")
    q = dict(zip(ik.coordinate_names, ik.coordinates[:, 0].T.astype(np.float64)))
    assert q["pelvis_rotation"][-1] > math.pi                          # through 180 degrees, not wrapped
    assert np.hypot(q["pelvis_tx"][-1] - q["pelvis_tx"][0], q["pelvis_tz"][-1] - q["pelvis_tz"][0]) > 2.5
    assert q["arm_add_r"].min() < -math.radians(130.0)
    assert min(q["elbow_flex_r"].min(), q["elbow_flex_l"].min()) >= math.radians(40.0)
    np.testing.assert_allclose(q["pro_sup_r"], 1.5708, atol=1e-6)
    np.testing.assert_allclose(q["pro_sup_l"], 1.5708, atol=1e-6)
    assert np.max(np.abs(q["lumbar_extension"])) < math.radians(COORDINATE_TOL_DEG)
    # The model keypoints are the measured points, to the fit.
    names = ik.keypoint_names
    np.testing.assert_allclose(ik.model_keypoints[:, 0, [names.index(n) for n in IK_NAMES]],
                               truth["markers"], atol=FIT_TOL_M)


IK_NAMES = ['neck', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
            'hip', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_big_toe',
            'right_big_toe', 'left_small_toe', 'right_small_toe', 'left_heel', 'right_heel']


def test_known_answer_record(known, model, binding):
    run, record = known
    assert read_run_record(run / "records" / "ik.json") == record
    assert record.status == "completed" and record.stage == "ik" and record.run_id == "run" and record.models == {}
    assert record.inputs["pose3d_filt"] == {"file": "pose3d_filt.h5", "sha256": sha256_file(run / "pose3d_filt.h5")}
    assert record.inputs["model_person0"] == {
        "model": {"file": MODEL_FILE, "sha256": sha256_file(model / MODEL_FILE)},
        "record": {"file": SCALE_RECORD, "sha256": sha256_file(model / SCALE_RECORD)}}
    assert set(record.inputs["kinematic_binding"]) == {"binding", "kinematic_model", "markers", "scaling_setup",
                                                       "ik_setup"}
    assert record.inputs["kinematic_binding"]["kinematic_model"]["sha256"] == sha256_file(binding.model_file)
    assert record.outputs == {
        "ik": {"file": "ik.h5", "sha256": sha256_file(run / "ik.h5")},
        "ik_opensim": {"person0_mot": {"file": "ik_opensim_person0.mot",
                                       "sha256": sha256_file(run / "ik_opensim" / "ik_opensim_person0.mot")},
                       "person0_osim": {"file": "ik_opensim_person0.osim",
                                        "sha256": sha256_file(run / "ik_opensim" / "ik_opensim_person0.osim")}}}
    assert record.execution == {"child_timeout_rule": CHILD_TIMEOUT_RULE, "child_timeout_s": {"person0": 80.0}}
    assert record.parameters == ik_parameters({}) and record.fixed == fixed_values()
    assert record.fingerprint == ik_run_fingerprint({}, run, None, models={0: model})
    assert record.software["opensim"]
    qa = record.qa
    assert list(qa) == ["n_frames", "fps", "n_persons", "n_keypoints", "n_ik_keypoints", "n_coordinates", "n_bodies",
                        "world_up_axis", "persons"]
    assert (qa["n_frames"], qa["fps"], qa["n_persons"], qa["n_keypoints"], qa["n_ik_keypoints"], qa["n_coordinates"],
            qa["n_bodies"], qa["world_up_axis"]) == (N_WALK, FPS, 1, 26, 20, 39, 22, "z")
    person = qa["persons"][0]
    assert list(person) == ["person", "model", "frames_with_person", "frames_solved", "runs_of_frames", "fit_error_m",
                            "keypoint_error_median_m", "frames_at_a_limit", "solve_time_s"]
    assert person["model"]["folder"] == str(model) and person["model"]["subject_id"] is None
    assert person["model"]["model_fit_m"] < 0.05        # the walk's pairs are about the standing ones
    assert (person["frames_with_person"], person["frames_solved"], person["runs_of_frames"]) == (
        N_WALK, N_WALK, [[0, N_WALK - 1]])
    assert set(person["fit_error_m"]) == {"median", "p95", "max", "max_frame"}
    assert list(person["keypoint_error_median_m"]) == [n for n in run_names(run) if n in IK_NAMES]   # file order
    assert all(v < FIT_TOL_M for v in person["keypoint_error_median_m"].values())
    # Every clamped, unlocked coordinate: the 12 unclamped and the locked ones are not listed.
    assert sorted(person["frames_at_a_limit"]) == sorted(
        ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r", "hip_flexion_l",
         "hip_adduction_l", "hip_rotation_l", "knee_angle_l", "ankle_angle_l", "lumbar_extension", "lumbar_bending",
         "lumbar_rotation", "elbow_flex_r", "elbow_flex_l"])
    assert person["solve_time_s"] > 0


def run_names(run):
    return read_ik(run / "ik.h5").keypoint_names


def test_the_shipped_ik_setup_agrees_with_the_defaults(binding):
    # The binding's ik_setup.xml (for the OpenSim GUI) and the stage's defaults say the same: every IK keypoint
    # at keypoint_weight, lumbar_extension towards lumbar_extension_target at lumbar_extension_weight.
    p, x = ik_parameters({}), fixed_values()
    assert p["keypoint_weights"]["value"] == {}
    assert sorted((t.name, t.weight) for t in binding.marker_tasks) == sorted(
        (name, p["keypoint_weight"]["value"]) for name in binding.ik_keypoints)
    assert [(t.name, t.weight, t.value) for t in binding.coordinate_tasks] == [
        (ik_stage.LUMBAR_COORDINATE, p["lumbar_extension_weight"]["value"], x["lumbar_extension_target"]["value"])]


def test_the_opensim_files(known, model):
    run, record = known
    ik = read_ik(run / "ik.h5")
    times, names, values = read_ik_mot(run / "ik_opensim" / "ik_opensim_person0.mot")
    assert names == ik.coordinate_names
    np.testing.assert_allclose(times, np.arange(N_WALK) / FPS, atol=1e-8)
    q = ik.coordinates[:, 0].astype(np.float64)
    expected = np.where([kind == "rotation" for kind in ik.coordinate_kinds], np.degrees(q), q)
    np.testing.assert_allclose(values, expected, atol=1e-4)   # .mot holds float64 values; ik.h5 float32
    root = ET.parse(run / "ik_opensim" / "ik_opensim_person0.osim").getroot()
    assert root.find(".//ForceSet/objects") is None or len(root.find(".//ForceSet/objects")) == 0
    coordinates = {c.get("name"): c for c in root.iter("Coordinate")}
    for name in fixed_values()["unclamped_coordinates"]["value"]:
        assert coordinates[name].find("clamped").text.strip() == "false", name
    for name in ("pro_sup_r", "pro_sup_l"):
        assert coordinates[name].find("locked").text.strip() == "true"
        assert float(coordinates[name].find("default_value").text) == pytest.approx(1.5708)
    generic = ET.parse(model / MODEL_FILE).getroot()
    assert len(generic.find(".//ForceSet/objects")) > 0                        # the frozen model keeps its forces


# --- smaller cases ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def short(tmp_path_factory, truth, model, binding, keypoint_names):
    """ik_run on the walk's first N_SHORT frames, one person. Returns the Ik."""
    run = new_run(tmp_path_factory.mktemp("short") / "run", keypoint_names,
                  *pose_points(truth, binding, keypoint_names, np.arange(N_SHORT)))
    ik_run({}, run, None, models={0: model})
    return read_ik(run / "ik.h5")


def test_a_missing_keypoint_makes_two_runs_each_assembled_from_the_default_pose(tmp_path, truth, model, binding,
                                                                               keypoint_names):
    points, state = pose_points(truth, binding, keypoint_names, np.arange(N_SHORT))
    knee = keypoint_names.index("right_knee")
    points[5, 0, knee], state[5, 0, knee] = np.nan, 0
    record = ik_run({}, new_run(tmp_path / "two", keypoint_names, points, state), None, models={0: model})
    assert record.qa["persons"][0]["runs_of_frames"] == [[0, 4], [6, N_SHORT - 1]]
    assert record.qa["persons"][0]["frames_solved"] == N_SHORT - 1
    assert record.execution["child_timeout_s"] == {"person0": 60.0 + 0.5 * (N_SHORT - 1)}
    ik = read_ik(tmp_path / "two" / "ik.h5")
    assert ik.solved[:, 0].tolist() == [1] * 5 + [0] + [1] * (N_SHORT - 6)
    assert np.isnan(ik.coordinates[5]).all() and np.isnan(ik.segment_poses[5]).all()
    # The second run equals a solve that starts at frame 6: assembled from the default pose, not from frame 4.
    points[:6, 0, knee], state[:6, 0, knee] = np.nan, 0
    ik_run({}, new_run(tmp_path / "late", keypoint_names, points, state), None, models={0: model})
    late = read_ik(tmp_path / "late" / "ik.h5")
    assert np.array_equal(ik.coordinates[6:], late.coordinates[6:])
    assert np.array_equal(ik.segment_poses[6:], late.segment_poses[6:])


def test_two_persons_one_model_solves_that_row_only(tmp_path, truth, model, binding, keypoint_names, short):
    points, state = pose_points(truth, binding, keypoint_names, np.arange(N_SHORT), persons=2)
    points[:, 0] += np.float32(3.0)                     # row 0: someone else, 3 m away
    points[8:, 0], state[8:, 0] = np.nan, 0             # and gone after frame 7
    record = ik_run({}, new_run(tmp_path / "run", keypoint_names, points, state), None, models={1: model})
    ik = read_ik(tmp_path / "run" / "ik.h5")
    assert ik.n_persons == 2 and not ik.solved[:, 0].any() and ik.solved[:, 1].all()
    assert np.isnan(ik.coordinates[:, 0]).all() and np.isnan(ik.model_keypoints[:, 0]).all()
    assert not ik.keypoint_used[:, 0].any()
    assert np.array_equal(ik.coordinates[:, 1], short.coordinates[:, 0])   # as the same person alone
    assert record.qa["persons"][0] == {"person": 0, "model": None, "frames_with_person": 8, "frames_solved": 0}
    assert record.qa["persons"][1]["frames_solved"] == N_SHORT
    assert sorted(record.outputs["ik_opensim"]) == ["person1_mot", "person1_osim"]
    assert sorted(p.name for p in (tmp_path / "run" / "ik_opensim").iterdir()) == ["ik_opensim_person1.mot",
                                                                                   "ik_opensim_person1.osim"]
    assert list(record.execution["child_timeout_s"]) == ["person1"]


def test_a_keypoint_weighted_0_does_not_enter_the_solve(tmp_path, truth, model, binding, keypoint_names):
    config = {"keypoint_weights": {"right_wrist": 0}}
    points, state = pose_points(truth, binding, keypoint_names, np.arange(N_SHORT))
    record = ik_run({}, new_run(tmp_path / "a", keypoint_names, points, state), config, models={0: model})
    assert record.parameters["keypoint_weights"] == {"value": {"right_wrist": 0}, "source": "user"}
    wrist = keypoint_names.index("right_wrist")
    points[:, 0, wrist] += np.float32(0.05)             # the wrist moved 5 cm: nothing may change
    ik_run({}, new_run(tmp_path / "b", keypoint_names, points, state), config, models={0: model})
    a, b = read_ik(tmp_path / "a" / "ik.h5"), read_ik(tmp_path / "b" / "ik.h5")
    assert np.array_equal(a.coordinates, b.coordinates)
    assert not a.keypoint_used[:, 0, wrist].any()
    used = [keypoint_names.index(n) for n in IK_NAMES if n != "right_wrist"]
    assert a.keypoint_used[:, 0, used].all()
    assert np.isfinite(a.model_keypoints[:, 0, wrist]).all()      # still read from the model


# --- refusals and failures ----------------------------------------------------------------------------------

def copy_model(model, folder):
    shutil.copytree(model, folder)
    return folder


def assert_failed_and_clean(run):
    record = read_run_record(run / "records" / "ik.json")
    assert record.status == "failed" and record.outputs == {}
    assert not (run / "ik.h5").exists() and not (run / "ik_opensim").exists()
    return record


@pytest.fixture
def short_run(tmp_path, truth, binding, keypoint_names):
    return new_run(tmp_path / "run", keypoint_names, *pose_points(truth, binding, keypoint_names, np.arange(4)))


def test_a_model_of_another_binding_is_refused(tmp_path, model, short_run):
    other = copy_model(model, tmp_path / "other")
    text = (other / SCALE_RECORD).read_text(encoding="utf-8")
    (other / SCALE_RECORD).write_text(text.replace('"name": "halpe26_rlu2023"', '"name": "another_binding"', 1),
                                      encoding="utf-8")
    with pytest.raises(ValueError, match="binding.name: is 'another_binding'"):
        ik_run({}, short_run, None, models={0: other})
    assert_failed_and_clean(short_run)


def test_a_changed_model_folder_is_refused(tmp_path, model, short_run):
    changed = copy_model(model, tmp_path / "changed")
    with open(changed / MODEL_FILE, "a", encoding="utf-8") as f:
        f.write("<!-- changed -->\n")
    with pytest.raises(ValueError, match=f"{MODEL_FILE}: SHA-256"):
        ik_run({}, short_run, None, models={0: changed})
    assert_failed_and_clean(short_run)


def test_a_row_not_in_the_file_is_refused(model, short_run):
    with pytest.raises(ValueError, match="person row 1, but .* has 1 person rows"):
        ik_run({}, short_run, None, models={1: model})
    assert_failed_and_clean(short_run)


def test_a_pose_of_another_keypoint_set_is_refused(tmp_path, truth, binding, keypoint_names, model):
    run = make_run(tmp_path / "run", keypoint_names, *pose_points(truth, binding, keypoint_names, np.arange(4)),
                   keypoint_set="COCO_17")
    with pytest.raises(ValueError, match="keypoint_set"):
        ik_run({}, run, None, models={0: model})


@pytest.mark.parametrize("models, match", [
    (None, "models must be a non-empty dict"), ({}, "models must be a non-empty dict"),
    ({-1: "x"}, "person row must be an integer >= 0"), ({True: "x"}, "person row must be an integer >= 0"),
    ({0: "relative/folder"}, "is not an absolute path to an existing folder"),
])
def test_bad_models_arguments_are_refused_before_anything_is_written(short_run, models, match):
    with pytest.raises(ValueError, match=match):
        ik_run({}, short_run, None, models=models)
    assert not (short_run / "records" / "ik.json").exists()


@pytest.mark.parametrize("config, match", [
    ({"keypoint_weights": {"nose": 1.0}}, "'nose' is not an IK keypoint"),
    ({"keypoint_weight": 0}, "every IK keypoint has weight 0"),
    ({"keypoint_weight": -1.0}, "keypoint_weight must be a finite number of 0 or more"),
    ({"keypoint_weight": True}, "keypoint_weight must be a finite number of 0 or more"),
    ({"lumbar_extension_weight": float("nan")}, "lumbar_extension_weight must be a finite number"),
    ({"kinematic_binding": "nothing"}, "kinematic_binding"),
    ({"unknown": 1}, "unknown keys"),
])
def test_bad_ik_configs_are_refused(config, match):
    with pytest.raises(ValueError, match=match):
        ik_parameters(config)


def test_one_weight_above_0_is_enough():
    weights = {name: 0 for name in IK_NAMES}
    weights["hip"] = 1.0
    assert ik_parameters({"keypoint_weights": weights})["keypoint_weights"]["source"] == "user"


def test_existing_outputs_are_not_overwritten(model, short_run):
    for name in ("ik.h5", "records/ik.json", "ik_opensim"):
        path = short_run / name
        path.mkdir(parents=True) if name == "ik_opensim" else path.write_text("x")
        with pytest.raises(ValueError, match="already exists; not overwriting"):
            ik_run({}, short_run, None, models={0: model})
        shutil.rmtree(path) if path.is_dir() else path.unlink()


def test_a_failed_solve_writes_a_failed_record_and_leaves_no_output(model, short_run, monkeypatch):
    monkeypatch.setattr(ik_stage, "child_timeout_s", lambda n_frames: 0.01)
    with pytest.raises(RuntimeError, match="ik: OpenSim solve did not finish in 0.01 s"):
        ik_run({}, short_run, None, models={0: model})
    record = assert_failed_and_clean(short_run)
    assert record.warnings == ["RuntimeError: ik: OpenSim solve did not finish in 0.01 s"]
    assert record.execution == {"child_timeout_rule": CHILD_TIMEOUT_RULE, "child_timeout_s": {"person0": 0.01}}
    assert record.fingerprint == ik_run_fingerprint({}, short_run, None, models={0: model})


# --- matching models to persons -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model_10(tmp_path_factory, model_points, keypoint_names):
    """A second model: the person at their own size (1.0)."""
    return scaled_model(tmp_path_factory.mktemp("model10"), model_points, keypoint_names, 1.0)


def standing_run(folder, model_points, names, scales):
    """One standing person per scale, 20 frames."""
    parts = [standing_points(model_points, names, scale=s) for s in scales]
    return make_run(folder, names, np.concatenate([p for p, _ in parts], axis=1),
                    np.concatenate([s for _, s in parts], axis=1))


def test_match_two_models_of_two_sizes(tmp_path, model, model_10, model_points, keypoint_names):
    run = standing_run(tmp_path / "run", model_points, keypoint_names, [1.0, 1.1])
    result = ik_match_models(run, [model, model_10])
    assert result["assignment"] == {0: str(model_10), 1: str(model)}
    assert result["cost_m"][0][str(model_10)] < 1e-6 and result["cost_m"][1][str(model)] < 1e-6
    assert result["cost_m"][0][str(model)] > 0.01 and result["cost_m"][1][str(model_10)] > 0.01


def test_match_more_persons_than_models(tmp_path, model, model_points, keypoint_names):
    run = standing_run(tmp_path / "run", model_points, keypoint_names, [1.3, 1.1, 0.9])
    result = ik_match_models(run, [model])
    assert result["assignment"] == {1: str(model)}
    assert sorted(result["cost_m"]) == [0, 1, 2]


def test_match_refuses_relative_paths(model):
    with pytest.raises(ValueError, match="run_dir must be absolute"):
        ik_match_models(Path("relative"), [model])


# --- the fingerprint ----------------------------------------------------------------------------------------

INPUT_HASHES = {"pose3d_filt": "a" * 64}
MODEL_HASHES = {"kinematic_binding": {name: "b" * 64 for name in ("binding", "kinematic_model", "markers",
                                                                   "scaling_setup", "ik_setup")},
                "person0": {"model_scaled": "c" * 64, "ik_scale_record": "d" * 64}}
LIBRARIES = {"opensim": "4.6", "numpy": "2.4.6"}


def test_ik_fingerprint_ignores_sources_and_recorded_only_libraries():
    p, fixed = ik_parameters({}), fixed_values()
    base = ik_fingerprint(INPUT_HASHES, MODEL_HASHES, p, fixed, LIBRARIES)
    user = {k: dict(v, source="user") for k, v in p.items()}
    elsewhere = {k: dict(v, source="elsewhere") for k, v in fixed.items()}
    assert ik_fingerprint(INPUT_HASHES, MODEL_HASHES, user, elsewhere, dict(LIBRARIES, numpy="1.0")) == base
    assert ik_fingerprint(INPUT_HASHES, MODEL_HASHES, p, fixed, dict(LIBRARIES, opensim="4.5")) != base
    other = dict(MODEL_HASHES, person0={"model_scaled": "e" * 64, "ik_scale_record": "d" * 64})
    assert ik_fingerprint(INPUT_HASHES, other, p, fixed, LIBRARIES) != base
    assert ik_fingerprint(INPUT_HASHES, dict(MODEL_HASHES, person1=MODEL_HASHES["person0"]), p, fixed,
                          LIBRARIES) != base
    assert ik_fingerprint(INPUT_HASHES, MODEL_HASHES, ik_parameters({"lumbar_extension_weight": 0.2}), fixed,
                          LIBRARIES) != base


def test_ik_fingerprint_value_pinned():
    # Session 9f code (SPEC_VERSION 0.1, 17 Dec 2026). Moving defaults or fixed values between files must not
    # change it.
    assert (ik_fingerprint(INPUT_HASHES, MODEL_HASHES, ik_parameters({}), fixed_values(), LIBRARIES)
            == "sha256:a1a39a8fcfd61547a218f939ab066222b114bbb6851832f9d8d96e51c5d6becf")


# --- through the runner -------------------------------------------------------------------------------------

UPSTREAM = "upstream"


def upstream_parameters(section):
    unknown = sorted(set(section) - {"shift"})
    if unknown:
        raise ValueError(f"upstream config: unknown keys {unknown}")
    return {"shift": {"value": section.get("shift", 0.0), "source": "user" if "shift" in section else "default"}}


def upstream_fingerprint(videos, output_dir, config, video_hashes, source):
    return fingerprint(input_hashes={"source": sha256_file(source / "pose3d_filt.h5")},
                       parameters={"shift": upstream_parameters(config)["shift"]["value"]}, fixed={},
                       spec_version="0.1", model_hashes={}, library_versions={})


def upstream_run(videos, output_dir, config, device, workers, video_hashes, source):
    """Stands in for the first four stages: copies the source's pose3d_filt.h5 (shifted along x by `shift`
    metres) and its records/pose2d.json (the keypoint set the ik stage reads)."""
    from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt

    output_dir = Path(output_dir)
    pose = read_pose3d_filt(source / "pose3d_filt.h5")
    points = pose.points.copy()
    points[..., 0] += np.float32(upstream_parameters(config)["shift"]["value"])
    write_pose3d_filt(output_dir / "pose3d_filt.h5", dataclasses.replace(pose, points=points))
    (output_dir / "records").mkdir(exist_ok=True)
    shutil.copyfile(source / "records" / "pose2d.json", output_dir / "records" / "pose2d.json")
    stamp = datetime(2026, 12, 17, tzinfo=timezone.utc).isoformat()
    record = RunRecord(stage=UPSTREAM, spec_version="0.1", run_id=output_dir.name, status="completed",
                       started_at=stamp, finished_at=stamp, duration_s=0.0, inputs={},
                       outputs={UPSTREAM: {"file": "pose3d_filt.h5",
                                           "sha256": sha256_file(output_dir / "pose3d_filt.h5")}},
                       parameters=upstream_parameters(config),
                       fingerprint=upstream_fingerprint(videos, output_dir, config, video_hashes, source))
    write_run_record(output_dir / "records" / "upstream.json", record)
    return record


@pytest.fixture
def chain(tmp_path, truth, binding, keypoint_names, monkeypatch, tiny_video):
    """The stage list (upstream, ik) and the arguments of _process_trial."""
    monkeypatch.setitem(config_module.SECTION_VALIDATORS, UPSTREAM, upstream_parameters)
    source = new_run(tmp_path / "source", keypoint_names, *pose_points(truth, binding, keypoint_names, np.arange(4)))
    upstream = Stage(name=UPSTREAM, output_file="pose3d_filt.h5", record_file="records/upstream.json", reads=(),
                     fingerprint=functools.partial(upstream_fingerprint, source=source),
                     run=functools.partial(upstream_run, source=source))
    videos = {"cam01": tiny_video(tmp_path / "trial" / "trial_cam01.mp4", n_frames=2)}
    return (upstream, IK), dict(videos=videos, calibration=None, sync=None, output_dir=tmp_path / "run", config=None,
                                device="cpu", workers=1, video_hashes=None, force_from=None, stop_after=None)


def call(chain, **arguments):
    stages, args = chain
    return _process_trial(**dict(args, **arguments), stages=stages)


def outcomes(result):
    return {name: (r["outcome"], r["reason"]) for name, r in result.items()}


def test_runner_freezes_the_models_then_skips(chain, model):
    run = chain[1]["output_dir"]
    result = call(chain, models={0: model})
    assert outcomes(result) == {UPSTREAM: ("ran", "no output file"), "ik": ("ran", "an earlier stage ran")}
    frozen = run / "inputs" / "models" / "person0"
    assert sorted(p.name for p in frozen.iterdir()) == ["ik_scale.json", "ik_scale_setup.xml", "model_scaled.osim"]
    for p in frozen.iterdir():
        assert p.read_bytes() == (model / p.name).read_bytes()
    record = result["ik"]["record"]
    assert record.qa["persons"][0]["model"]["folder"] == "inputs/models/person0"   # read from the frozen copy
    assert outcomes(call(chain, models={0: model})) == {UPSTREAM: ("skipped", None), "ik": ("skipped", None)}


def test_runner_changed_ik_parameter_reruns_ik_only(chain, model):
    call(chain, models={0: model})
    result = call(chain, models={0: model}, config={"ik": {"lumbar_extension_weight": 0.2}})
    assert outcomes(result) == {UPSTREAM: ("skipped", None), "ik": ("ran", "fingerprint differs")}


def test_runner_without_models_ik_is_not_run(chain, model):
    result = call(chain)
    assert outcomes(result) == {UPSTREAM: ("ran", "no output file"), "ik": ("not run", "no model given")}
    run = chain[1]["output_dir"]
    assert not (run / "inputs").exists() and not (run / "ik.h5").exists()


def test_runner_upstream_rerun_removes_ik_files_and_a_stale_folder(chain, model):
    run = chain[1]["output_dir"]
    call(chain, models={0: model})
    assert (run / "ik_opensim").is_dir()
    result = call(chain, config={UPSTREAM: {"shift": 0.5}})                 # no models: ik not run
    assert outcomes(result) == {UPSTREAM: ("ran", "fingerprint differs"), "ik": ("not run", "no model given")}
    assert not (run / "ik.h5").exists() and not (run / "records" / "ik.json").exists()
    assert not (run / "ik_opensim").exists()
    # A leftover folder of a killed run is removed before ik runs again.
    (run / "ik_opensim").mkdir()
    (run / "ik_opensim" / "stale.mot").write_text("x")
    result = call(chain, models={0: model}, config={UPSTREAM: {"shift": 0.5}})
    assert outcomes(result) == {UPSTREAM: ("skipped", None), "ik": ("ran", "no output file")}
    assert sorted(p.name for p in (run / "ik_opensim").iterdir()) == ["ik_opensim_person0.mot",
                                                                      "ik_opensim_person0.osim"]


def test_runner_refuses_force_from_ik_without_models(chain):
    with pytest.raises(ValueError, match="force_from 'ik' names a stage that needs models, but models is None"):
        call(chain, force_from="ik")
    assert not chain[1]["output_dir"].exists()


def test_runner_refuses_another_model_for_the_same_person(chain, model, model_10):
    run = chain[1]["output_dir"]
    call(chain, models={0: model})
    before = {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="differs from this run's frozen copy .* another model needs a new run"):
        call(chain, models={0: model_10})
    assert {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()} == before
    # Another person is simply frozen.
    result = call(chain, models={0: model, 1: model_10}, stop_after=UPSTREAM)
    assert (run / "inputs" / "models" / "person1" / MODEL_FILE).read_bytes() == (model_10 / MODEL_FILE).read_bytes()
    assert outcomes(result) == {UPSTREAM: ("skipped", None), "ik": ("not run", None)}


def test_runner_refuses_a_bad_model_before_anything_is_written(chain, tmp_path, model):
    changed = copy_model(model, tmp_path / "changed")
    (changed / MODEL_FILE).write_bytes((changed / MODEL_FILE).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="process_trial: models: person 0: .*SHA-256"):
        call(chain, models={0: changed})
    assert not chain[1]["output_dir"].exists()


def test_seed_copies_the_ik_files(chain, model, tmp_path):
    run = chain[1]["output_dir"]
    call(chain, models={0: model})
    copied = _seed_run(tmp_path / "seeded", run, stages=chain[0])
    assert copied == [UPSTREAM, "ik"]
    for name in ("ik.h5", "records/ik.json", "ik_opensim/ik_opensim_person0.mot", "ik_opensim/ik_opensim_person0.osim"):
        assert (tmp_path / "seeded" / name).read_bytes() == (run / name).read_bytes()
    assert not (tmp_path / "seeded" / "inputs").exists()
    result = call(chain, output_dir=tmp_path / "seeded", models={0: model})
    assert outcomes(result) == {UPSTREAM: ("skipped", None), "ik": ("skipped", None)}
