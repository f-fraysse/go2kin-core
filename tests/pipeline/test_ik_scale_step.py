"""The scaling step on synthetic run folders with known answers. These tests run OpenSim (in child processes)."""

import os
import shutil
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import numpy as np
import pytest

from go2kin_core.formats.ik_scale_formats import (
    MODEL_FILE,
    RECORD_FILE,
    SETUP_FILE,
    check_ik_scale_folder,
    read_ik_scale_record,
    read_setup_factors,
)
from go2kin_core.formats.kinematic_binding import find_kinematic_binding
from go2kin_core.formats.model_facts import packaged_model_facts
from go2kin_core.formats.pose3d_filt_formats import Pose3dFilt, write_pose3d_filt
from go2kin_core.formats.run_record import RunRecord, write_run_record
from go2kin_core.formats.subject import Subject, write_subject
from go2kin_core.methods.ik_scale_methods import opensim_to_world
from go2kin_core.pipeline import ik_scale_step
from go2kin_core.pipeline.ik_scale_step import ik_scale_model, model_marker_positions

N_FRAMES = 20
FPS = 100.0
SCALE = 1.1                       # the whole body, about the origin
LEG_SCALE = 1.2                   # the legs' measurements, in the test of different factors
LEG_POINTS = {"left": ["left_knee", "left_ankle", "left_heel", "left_big_toe", "left_small_toe"],
              "right": ["right_knee", "right_ankle", "right_heel", "right_big_toe", "right_small_toe"]}
TOL = 1e-6


@pytest.fixture(scope="module")
def binding():
    return find_kinematic_binding("halpe26_rlu2023")


@pytest.fixture(scope="module")
def keypoint_names():
    """The HALPE_26 names in the pose models' order (their packaged facts; every pose model lists the same)."""
    names = {tuple(f.data["keypoint_names"]["value"]) for f in packaged_model_facts() if f.role == "pose"}
    assert len(names) == 1
    return list(names.pop())


@pytest.fixture(scope="module")
def model_points(binding):
    """The binding's markers on the unscaled model, default pose: name -> (3,), metres, OpenSim ground."""
    return model_marker_positions(binding)


def standing_points(model_points, names, scale=SCALE, leg_scale=None):
    """One person standing still: the model's marker positions enlarged by `scale` about the origin (and the
    leg points by leg_scale / scale more, about their hip), in the calibration world. Head keypoints arbitrary.

    returns : float32 (N_FRAMES, 1, K, 3), uint8 (N_FRAMES, 1, K)
    """
    rng = np.random.default_rng(0)
    world = {}
    for name in names:
        world[name] = scale * model_points[name] if name in model_points else rng.normal(size=3)
    if leg_scale is not None:
        for side, points in LEG_POINTS.items():
            hip = world[f"{side}_hip"]
            for name in points:
                world[name] = hip + (leg_scale / scale) * (world[name] - hip)
    frame = np.array([opensim_to_world(world[n]) if n in model_points else world[n] for n in names])   # (K, 3)
    points = np.broadcast_to(frame, (N_FRAMES, 1, len(names), 3)).astype(np.float32).copy()
    return points, np.ones(points.shape[:3], dtype=np.uint8)


def make_run(folder, names, points, state, keypoint_set="HALPE_26"):
    """A run folder holding pose3d_filt.h5 and records/pose2d.json (only what the scaling step reads)."""
    (folder / "records").mkdir(parents=True)
    write_pose3d_filt(folder / "pose3d_filt.h5", Pose3dFilt(keypoint_names=list(names), fps=FPS, points=points,
                                                             state=state))
    stamp = datetime(2026, 12, 17, tzinfo=timezone.utc).isoformat()
    write_run_record(folder / "records" / "pose2d.json", RunRecord(
        stage="pose2d", spec_version="0.1", run_id=folder.name, status="completed", started_at=stamp,
        finished_at=stamp, duration_s=0.0, inputs={}, outputs={}, parameters={}, fingerprint="sha256:" + "0" * 64,
        models={"pose": {"keypoint_set": keypoint_set}}))
    return folder


@pytest.fixture(scope="module")
def known(tmp_path_factory, model_points, keypoint_names, binding):
    """The known answer: everything enlarged by 1.1, no subject. Returns (run folder, model folder, record)."""
    root = tmp_path_factory.mktemp("known")
    run = make_run(root / "run", keypoint_names, *standing_points(model_points, keypoint_names))
    binding_files = sorted(p.name for p in binding.folder.iterdir())
    cwd = os.getcwd()
    record = ik_scale_model(run, 0, (0, N_FRAMES - 1), root / "model")
    assert os.getcwd() == cwd                                         # the working folder is never changed
    assert sorted(p.name for p in binding.folder.iterdir()) == binding_files   # no opensim.log beside the model
    assert "opensim" not in sys.modules                               # OpenSim ran in child processes only
    return run, root / "model", record


def body_geometry_scales(osim_path):
    """Body name -> list of the scale_factors of its attached geometry, read from an .osim with ElementTree.

    Only attached_geometry: a frame's own FrameGeometry (the axes drawn at a frame) also has scale_factors,
    and scaling leaves it alone.
    """
    root = ET.parse(osim_path).getroot()
    return {body.get("name"): [[float(v) for v in el.text.split()]
                               for el in body.findall("attached_geometry/*/scale_factors")]
            for body in root.iter("Body")}


# --- the known answer -------------------------------------------------------------------------------------

def test_known_answer_every_factor_is_1_1_and_every_sd_0(known, model_points):
    _, _, record = known
    assert record["status"] == "completed" and record["error"] is None
    assert len(record["measurements"]) == 7
    for name, m in record["measurements"].items():
        assert m["factor"] == pytest.approx(SCALE, abs=TOL), name
        for pair in m["pairs"]:
            a, b = pair["keypoints"]
            assert pair["frames_used"] == N_FRAMES
            assert pair["sd_m"] == pytest.approx(0.0, abs=1e-12)
            assert pair["model_m"] == pytest.approx(np.linalg.norm(model_points[a] - model_points[b]), abs=1e-12)
            assert pair["ratio"] == pytest.approx(SCALE, abs=TOL)
    assert record["factor_range"]["min"] == pytest.approx(SCALE, abs=TOL)
    assert record["factor_range"]["max"] == pytest.approx(SCALE, abs=TOL)


def test_known_answer_the_model_is_scaled_by_1_1(known, binding):
    _, folder, _ = known
    scaled, generic = body_geometry_scales(folder / MODEL_FILE), body_geometry_scales(binding.model_file)
    assert set(scaled) == set(binding.model_bodies)
    for body in binding.model_bodies:
        np.testing.assert_allclose(np.array(scaled[body]) / np.array(generic[body]), SCALE, rtol=0, atol=TOL)


def test_known_answer_the_model_has_the_bindings_markers(known, binding):
    _, folder, _ = known
    markers = ET.parse(folder / MODEL_FILE).getroot().find("Model/MarkerSet/objects")
    assert {m.get("name"): m.findtext("socket_parent_frame") for m in markers.iter("Marker")} == \
        {m.name: f"/bodyset/{m.body}" for m in binding.markers}


def test_without_subject_the_model_keeps_the_generic_mass_and_the_record_warns(known):
    _, _, record = known
    assert record["inputs"]["subject"] is None
    assert record["model_mass_kg"] == pytest.approx(75.337, abs=1e-9)
    assert record["warnings"] == ["no subject mass given: the scaled model keeps the generic model's total mass, "
                                  "75.337 kg"]


def test_the_folder_holds_exactly_three_files_and_the_setup_names_the_factors(known, binding):
    _, folder, record = known
    assert sorted(p.name for p in folder.iterdir()) == sorted([MODEL_FILE, SETUP_FILE, RECORD_FILE])
    expected = {body: (m["factor"],) * 3 for m in record["measurements"].values() for body in m["bodies"]}
    assert read_setup_factors(folder / SETUP_FILE) == expected
    assert set(expected) == set(binding.model_bodies)


def test_the_record_names_the_inputs_and_outputs(known, binding):
    run, folder, record = known
    assert record == read_ik_scale_record(folder / RECORD_FILE)
    assert record["binding"] == {"name": "halpe26_rlu2023", "keypoint_set": "HALPE_26"}
    assert record["inputs"]["kinematic_model"]["sha256"] == binding.data["kinematic_model"]["sha256"]
    assert record["inputs"]["pose3d_filt"]["file"] == "pose3d_filt.h5"
    assert record["frames"] == {"first": 0, "last": N_FRAMES - 1, "fps": FPS}
    assert record["person"] == 0
    assert record["software"]["opensim"] == "4.6"


def test_the_folder_check_passes_then_fails_on_a_model_changed_by_one_byte(known, binding, tmp_path):
    _, folder, _ = known
    assert check_ik_scale_folder(folder, binding)["status"] == "completed"
    copy = tmp_path / "copy"
    shutil.copytree(folder, copy)
    data = bytearray((copy / MODEL_FILE).read_bytes())
    data[100] ^= 1
    (copy / MODEL_FILE).write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"model_scaled\.osim: SHA-256"):
        check_ik_scale_folder(copy, binding)


# --- mass and different factors ---------------------------------------------------------------------------

def test_a_subject_of_70_kg_gives_a_model_of_70_kg(tmp_path, model_points, keypoint_names):
    run = make_run(tmp_path / "run", keypoint_names, *standing_points(model_points, keypoint_names))
    write_subject(tmp_path / "subject.json", Subject(subject_id="S01", height_m=None, mass_kg=70.0))
    record = ik_scale_model(run, 0, (0, N_FRAMES - 1), tmp_path / "model", subject=tmp_path / "subject.json")
    assert record["model_mass_kg"] == pytest.approx(70.0, abs=TOL)
    assert record["inputs"]["subject"] == {"subject_id": "S01", "mass_kg": 70.0}
    assert record["warnings"] == []
    assert ET.parse(tmp_path / "model" / SETUP_FILE).getroot().findtext("ScaleTool/mass") == "70.0"


def test_each_measurement_gets_its_own_factor(tmp_path, model_points, keypoint_names):
    points, state = standing_points(model_points, keypoint_names, leg_scale=LEG_SCALE)
    run = make_run(tmp_path / "run", keypoint_names, points, state)
    record = ik_scale_model(run, 0, (0, N_FRAMES - 1), tmp_path / "model")
    factors = {name: m["factor"] for name, m in record["measurements"].items()}
    for name in ("thigh", "shank", "foot"):
        assert factors[name] == pytest.approx(LEG_SCALE, abs=TOL), name
    for name in ("torso", "arm", "forearm", "pelvis"):
        assert factors[name] == pytest.approx(SCALE, abs=TOL), name
    applied = read_setup_factors(tmp_path / "model" / SETUP_FILE)
    assert applied["femur_l"] == (factors["thigh"],) * 3 and applied["humerus_r"] == (factors["arm"],) * 3


def test_missing_frames_are_left_out_and_reported(tmp_path, model_points, keypoint_names):
    points, state = standing_points(model_points, keypoint_names)
    k, h = keypoint_names.index("right_heel"), keypoint_names.index("left_heel")
    state[:5, 0, k] = 0                                  # right heel missing in 5 frames
    points[:5, 0, k] = np.nan
    state[:, 0, h] = 0                                   # left heel missing in every frame
    points[:, 0, h] = np.nan
    run = make_run(tmp_path / "run", keypoint_names, points, state)
    record = ik_scale_model(run, 0, (0, N_FRAMES - 1), tmp_path / "model")
    left, right = record["measurements"]["foot"]["pairs"]
    assert left["frames_used"] == 0 and left["measured_m"] is None and left["ratio"] is None
    assert right["frames_used"] == N_FRAMES - 5
    assert record["measurements"]["foot"]["factor"] == pytest.approx(SCALE, abs=TOL)   # from the right pair alone
    assert "pair (left_heel, left_big_toe) of measurement 'foot' has no frame in frames 0 to 19: left out of the " \
           "factor" in record["warnings"]
    assert "pair (right_heel, right_big_toe) of measurement 'foot' has 15 of the 20 frames of the range" in \
           record["warnings"]


# --- refusals ---------------------------------------------------------------------------------------------

@pytest.fixture
def small_run(tmp_path, model_points, keypoint_names):
    return make_run(tmp_path / "run", keypoint_names, *standing_points(model_points, keypoint_names))


def test_refuses_an_existing_output_file_and_writes_nothing(small_run, tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / SETUP_FILE).write_text("mine", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists; not overwriting"):
        ik_scale_model(small_run, 0, (0, 5), folder)
    assert sorted(p.name for p in folder.iterdir()) == [SETUP_FILE]
    assert (folder / SETUP_FILE).read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("kwargs, message", [
    ({"run_dir": "relative/run"}, "run_dir must be an absolute path"),
    ({"person": -1}, "person must be an integer >= 0"),
    ({"person": True}, "person must be an integer >= 0"),
    ({"frames": (5, 2)}, "frames must be"),
    ({"frames": (0.0, 5)}, "frames must be"),
    ({"subject": "subject.json"}, "subject must be an absolute path"),
])
def test_refuses_bad_arguments_before_writing(small_run, tmp_path, kwargs, message):
    arguments = dict(run_dir=small_run, person=0, frames=(0, 5), output_dir=tmp_path / "model")
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ik_scale_model(**arguments)
    assert not (tmp_path / "model").exists()


def failed(folder, message):
    """Assert the folder holds a failed record whose error matches, and no model."""
    record = read_ik_scale_record(folder / RECORD_FILE)
    assert record["status"] == "failed" and message in record["error"]
    assert not (folder / MODEL_FILE).exists() and "model" not in record["outputs"]
    return record


def test_refuses_a_person_row_outside_the_file(small_run, tmp_path):
    with pytest.raises(ValueError, match="person 1 is outside"):
        ik_scale_model(small_run, 1, (0, 5), tmp_path / "model")
    failed(tmp_path / "model", "person 1 is outside")


def test_refuses_a_frame_range_outside_the_file(small_run, tmp_path):
    with pytest.raises(ValueError, match="frames 10 to 20 are outside"):
        ik_scale_model(small_run, 0, (10, 20), tmp_path / "model")
    record = failed(tmp_path / "model", "frames 10 to 20 are outside")
    assert record["frames"] == {"first": 10, "last": 20, "fps": FPS} and record["outputs"] == {}


def test_refuses_a_measurement_whose_pairs_have_no_frame(tmp_path, model_points, keypoint_names):
    points, state = standing_points(model_points, keypoint_names)
    for name in ("left_heel", "right_heel"):
        state[:, 0, keypoint_names.index(name)] = 0
        points[:, 0, keypoint_names.index(name)] = np.nan
    run = make_run(tmp_path / "run", keypoint_names, points, state)
    with pytest.raises(ValueError, match="measurement 'foot': no pair .* has a frame"):
        ik_scale_model(run, 0, (0, N_FRAMES - 1), tmp_path / "model")
    failed(tmp_path / "model", "it has no factor")


def test_refuses_a_keypoint_set_that_is_not_the_bindings(tmp_path, model_points, keypoint_names):
    run = make_run(tmp_path / "run", keypoint_names, *standing_points(model_points, keypoint_names),
                   keypoint_set="COCO_17")
    with pytest.raises(ValueError, match="keypoint_set: 'HALPE_26' does not match the pose model's 'COCO_17'"):
        ik_scale_model(run, 0, (0, 5), tmp_path / "model")
    failed(tmp_path / "model", "COCO_17")


def test_refuses_an_unknown_binding(small_run, tmp_path):
    with pytest.raises(ValueError, match="unknown binding"):
        ik_scale_model(small_run, 0, (0, 5), tmp_path / "model", binding="no_such_binding")
    record = failed(tmp_path / "model", "unknown binding")
    assert record["binding"] == {"name": "no_such_binding", "keypoint_set": None}


# --- failures after OpenSim ran ---------------------------------------------------------------------------

def test_a_failed_check_of_the_result_leaves_a_failed_record_the_setup_and_no_model(small_run, tmp_path, monkeypatch):
    def refuse(*args):
        raise ValueError("ik_scale: body 'femur_r' is scaled by [[1.0, 1.0, 1.0]] (test)")
    monkeypatch.setattr(ik_scale_step, "check_scaled_model", refuse)
    with pytest.raises(ValueError, match="femur_r"):
        ik_scale_model(small_run, 0, (0, 5), tmp_path / "model")
    record = failed(tmp_path / "model", "femur_r")
    assert sorted(p.name for p in (tmp_path / "model").iterdir()) == [RECORD_FILE, SETUP_FILE]
    assert list(record["outputs"]) == ["setup"]


def test_a_scaletool_failure_says_what_opensim_said(small_run, tmp_path, monkeypatch):
    original = ik_scale_step.write_ik_scale_setup

    def setup_naming_a_missing_model(path, scaling_setup_file, factors, mass_kg, model_file, output_model_file):
        original(path, scaling_setup_file, factors, mass_kg, "no_such_model.osim", output_model_file)
    monkeypatch.setattr(ik_scale_step, "write_ik_scale_setup", setup_naming_a_missing_model)
    with pytest.raises(RuntimeError, match="OpenSim scale failed") as info:
        ik_scale_model(small_run, 0, (0, 5), tmp_path / "model")
    assert "no_such_model.osim" in str(info.value)
    failed(tmp_path / "model", "OpenSim scale failed")


# --- regression -------------------------------------------------------------------------------------------

P01_FACTORS = {"torso": 0.96857, "arm": 0.89832, "forearm": 1.03291, "thigh": 0.91945, "shank": 0.89829,
               "foot": 0.95540, "pelvis": 0.95708}   # session 9d, check 5 (= session 9a's)


@pytest.mark.regression
def test_p01_mock_static_gives_the_session_9d_factors(regression_dir, tmp_path, binding):
    run = regression_dir / "P01_test_new_sync" / "runs" / "default"
    record = ik_scale_model(run, 0, (270, 290), tmp_path / "model")
    assert {name: round(m["factor"], 5) for name, m in record["measurements"].items()} == P01_FACTORS
    check_ik_scale_folder(tmp_path / "model", binding)
