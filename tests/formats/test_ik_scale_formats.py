"""The model folder's record, its setup writer and its folder check (no OpenSim)."""

import copy
import json
import xml.etree.ElementTree as ET

import pytest

from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.ik_scale_formats import (
    MODEL_FILE,
    RECORD_FILE,
    check_ik_scale_folder,
    ik_scale_record_from_dict,
    read_ik_scale_record,
    read_setup_factors,
    write_ik_scale_record,
    write_ik_scale_setup,
)
from go2kin_core.formats.kinematic_binding import find_kinematic_binding, read_scaling_setup

SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture(scope="module")
def shipped():
    return find_kinematic_binding("halpe26_rlu2023")


def pair(a, b, n=21, measured=0.35, sd=0.01, model=0.396):
    return {"keypoints": [a, b], "frames_used": n, "measured_m": measured if n else None,
            "sd_m": sd if n >= 2 else None, "model_m": model, "ratio": measured / model if n else None}


def valid_record(model_sha=SHA_B):
    """A completed record that passes every rule."""
    return {
        "schema_version": "0.1",
        "kind": "go2kin.ik_scale_record",
        "spec_version": "0.1",
        "status": "completed",
        "started_at": "2026-12-17T10:00:00+11:00",
        "finished_at": "2026-12-17T10:00:02+11:00",
        "duration_s": 1.9,
        "binding": {"name": "halpe26_rlu2023", "keypoint_set": "HALPE_26"},
        "inputs": {
            "pose3d_filt": {"file": "pose3d_filt.h5", "sha256": SHA_A},
            "kinematic_model": {"file": "RajagopalLaiUhlrich2023.osim",
                                "sha256": "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec"},
            "markers": {"file": "markers.xml", "sha256": SHA_A},
            "scaling_setup": {"file": "scaling_setup.xml", "sha256": SHA_A},
            "subject": {"subject_id": "P01", "mass_kg": 72.4},
        },
        "outputs": {"model": {"file": "model_scaled.osim", "sha256": model_sha},
                    "setup": {"file": "ik_scale_setup.xml", "sha256": SHA_A}},
        "person": 0,
        "frames": {"first": 270, "last": 290, "fps": 100.0},
        "fixed": {"axes": {"value": "X Y Z", "source": "session 9e prompt"}},
        "measurements": {
            "thigh": {"pairs": [pair("left_hip", "left_knee", measured=0.36), pair("right_hip", "right_knee", n=0)],
                      "factor": 0.36 / 0.396, "bodies": ["femur_r", "patella_r", "femur_l", "patella_l"]},
            "pelvis": {"pairs": [pair("right_hip", "left_hip", n=1, measured=0.2, model=0.21)],
                       "factor": 0.2 / 0.21, "bodies": ["pelvis"]},
        },
        "factor_range": {"min": 0.36 / 0.396, "max": 0.2 / 0.21},
        "model_mass_kg": 72.4,
        "software": {"go2kin_core": "0.1.0.dev0", "opensim": "4.6"},
        "warnings": [],
        "error": None,
    }


def failed_record():
    d = valid_record()
    d.update(status="failed", outputs={}, factor_range=None, model_mass_kg=None, measurements={},
             error="ValueError: frames 270 to 990 are outside pose3d_filt.h5")
    d["binding"]["keypoint_set"] = None
    d["inputs"]["markers"] = None
    d["frames"]["fps"] = None
    return d


# --- the record ---------------------------------------------------------------------------------------

def test_valid_record_write_then_read(tmp_path):
    record = valid_record()
    write_ik_scale_record(tmp_path / RECORD_FILE, record)
    assert read_ik_scale_record(tmp_path / RECORD_FILE) == record
    assert list(json.loads((tmp_path / RECORD_FILE).read_text(encoding="utf-8"))) == list(record)


def test_failed_record_is_valid():
    assert ik_scale_record_from_dict(failed_record())["status"] == "failed"


def setter(path, value):
    """A function that sets record[path] = value (path: keys separated by '/'; ints index lists)."""
    def apply(d):
        *parents, last = path.split("/")
        for key in parents:
            d = d[int(key)] if key.isdigit() else d[key]
        if value is DELETE:
            del d[last]
        else:
            d[int(last) if last.isdigit() else last] = value
    return apply


DELETE = object()

BROKEN = [
    (setter("kind", "go2kin.run_record"), "kind: expected"),
    (setter("schema_version", "0.2"), "schema_version: unknown version"),
    (setter("spec_version", ""), "spec_version: expected a non-empty string"),
    (setter("extra", 1), "extra: unknown field"),
    (setter("error", DELETE), "error: missing required field"),
    (setter("status", "done"), "status: expected one of"),
    (setter("started_at", "yesterday"), "started_at: not an ISO 8601 timestamp"),
    (setter("duration_s", -1), "duration_s: must be >= 0"),
    (setter("binding/name", ""), "binding.name: expected a non-empty string"),
    (setter("binding/keypoint_set", None), "binding.keypoint_set: expected a string"),
    (setter("inputs/pose3d_filt", None), "inputs.pose3d_filt: may be null only when status is 'failed'"),
    (setter("inputs/markers/file", "dir/markers.xml"), "inputs.markers.file: expected a file name without folder"),
    (setter("inputs/scaling_setup/sha256", "A" * 64), "inputs.scaling_setup.sha256: expected 64 lower-case"),
    (setter("inputs/subject/mass_kg", 0), "inputs.subject.mass_kg: must be > 0"),
    (setter("inputs/subject/height_m", 1.8), "inputs.subject.height_m: unknown field"),
    (setter("inputs/extra", None), "inputs.extra: unknown field"),
    (setter("outputs/model", DELETE), "outputs.model: missing required field"),
    (setter("outputs/model/file", "model.osim"), "outputs.model.file: expected 'model_scaled.osim'"),
    (setter("outputs/log", {"file": "a.log", "sha256": SHA_A}), "outputs.log: unknown field"),
    (setter("person", -1), "person: must be >= 0"),
    (setter("person", True), "person: expected an integer"),
    (setter("frames/last", 269), "frames.last: must be >= 270"),
    (setter("frames/first", 270.0), "frames.first: expected an integer"),
    (setter("frames/fps", None), "frames.fps: expected a number"),
    (setter("fixed/axes", {"value": "X Y Z"}), "fixed.axes.source: missing required field"),
    (setter("measurements", {}), "measurements: a completed record holds at least one measurement"),
    (setter("measurements/thigh/pairs", []), "measurements.thigh.pairs: expected a non-empty list"),
    (setter("measurements/thigh/bodies", []), "measurements.thigh.bodies: expected a non-empty list"),
    (setter("measurements/thigh/pairs/0/keypoints", ["left_hip", "left_hip"]),
     "measurements.thigh.pairs[0].keypoints: expected two different keypoint names"),
    (setter("measurements/thigh/pairs/0/frames_used", -2), "measurements.thigh.pairs[0].frames_used: must be >= 0"),
    (setter("measurements/thigh/pairs/0/measured_m", None), "measurements.thigh.pairs[0].measured_m: must be a number"),
    (setter("measurements/thigh/pairs/1/ratio", 0.9), "measurements.thigh.pairs[1].ratio: must be null here"),
    (setter("measurements/pelvis/pairs/0/sd_m", 0.0), "measurements.pelvis.pairs[0].sd_m: must be null here"),
    (setter("measurements/thigh/pairs/0/model_m", 0), "measurements.thigh.pairs[0].model_m: must be > 0"),
    (setter("measurements/thigh/factor", None), "measurements.thigh.factor: is null, but a pair has frames"),
    (setter("measurements/thigh/factor", -0.9), "measurements.thigh.factor: must be > 0"),
    (setter("factor_range/min", 0.5), "factor_range: expected the min and max of the factors"),
    (setter("factor_range", None), "factor_range: may be null only when status is 'failed'"),
    (setter("model_mass_kg", None), "model_mass_kg: expected a number"),
    (setter("warnings", ["ok", 3]), "warnings: expected a list of strings"),
    (setter("error", "ValueError: x"), "error: must be null when status is 'completed'"),
]


@pytest.mark.parametrize("breaker, message", BROKEN)
def test_each_rule_refused_when_broken(breaker, message):
    d = copy.deepcopy(valid_record())
    breaker(d)
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)").replace("[", r"\[")
                       .replace("]", r"\]").replace(".", r"\.")):
        ik_scale_record_from_dict(d)


FAILED_BROKEN = [
    (setter("error", None), "error: expected a string"),
    (setter("outputs", {"model": {"file": "model_scaled.osim", "sha256": SHA_A}}), "outputs.model: a failed record"),
    (setter("measurements", {"foot": {"pairs": [pair("left_heel", "left_big_toe", n=0)], "factor": 1.0,
                                      "bodies": ["calcn_l"]}}), "measurements.foot.factor: is a number, but no pair"),
]


@pytest.mark.parametrize("breaker, message", FAILED_BROKEN)
def test_failed_record_rules(breaker, message):
    d = failed_record()
    breaker(d)
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        ik_scale_record_from_dict(d)


def test_a_failed_record_may_hold_a_measurement_without_factor():
    d = failed_record()
    d["measurements"] = {"foot": {"pairs": [pair("left_heel", "left_big_toe", n=0)], "factor": None,
                                  "bodies": ["calcn_l"]}}
    ik_scale_record_from_dict(d)


def test_writer_refuses_an_invalid_record_and_writes_nothing(tmp_path):
    d = valid_record()
    d["person"] = -1
    with pytest.raises(ValueError, match="person"):
        write_ik_scale_record(tmp_path / RECORD_FILE, d)
    assert not (tmp_path / RECORD_FILE).exists()


def test_read_names_the_file(tmp_path):
    (tmp_path / RECORD_FILE).write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=r"ik_scale\.json: <json>: not valid JSON"):
        read_ik_scale_record(tmp_path / RECORD_FILE)
    with pytest.raises(ValueError, match="<file>: cannot be read"):
        read_ik_scale_record(tmp_path / "missing.json")


# --- the setup writer ------------------------------------------------------------------------------------

FACTORS = {"torso": 0.96857, "arm": 0.89832, "forearm": 1.03291, "thigh": 0.91945, "shank": 0.89829,
           "foot": 0.95540, "pelvis": 0.95708}


def test_setup_applies_each_factor_to_its_bodies_as_manual_scales(tmp_path, shipped):
    path = tmp_path / "ik_scale_setup.xml"
    write_ik_scale_setup(path, shipped.scaling_setup_file, FACTORS, 72.4, "model_generic.osim", "model_scaled.osim")
    tool = ET.parse(path).getroot().find("ScaleTool")
    assert tool.findtext("mass") == "72.4"
    assert tool.findtext("GenericModelMaker/model_file") == "model_generic.osim"
    assert tool.findtext("GenericModelMaker/marker_set_file") == "Unassigned"
    assert tool.findtext("ModelScaler/scaling_order").split() == ["manualScale"]
    assert [m.findtext("apply") for m in tool.iter("Measurement")] == ["false"] * 7
    assert tool.findtext("ModelScaler/output_model_file") == "model_scaled.osim"
    for name in ("ModelScaler/marker_file", "ModelScaler/output_scale_file", "MarkerPlacer/marker_file",
                 "MarkerPlacer/output_model_file"):
        assert tool.findtext(name) == "Unassigned"
    assert tool.findtext("MarkerPlacer/apply") == "false"
    expected = {body: (FACTORS[m.name],) * 3 for m in shipped.measurements for body in m.bodies}
    assert read_setup_factors(path) == expected
    assert len(expected) == 22 and set(expected) == set(shipped.model_bodies)
    # The measurements are still those of the binding: the setup is the binding's, with the run's changes.
    assert read_scaling_setup(path)[0] == shipped.measurements
    assert b"\r\n" not in path.read_bytes() and b"<!--" in path.read_bytes()   # LF, comments kept


def test_setup_without_mass_leaves_the_mass_unscaled(tmp_path, shipped):
    path = tmp_path / "setup.xml"
    write_ik_scale_setup(path, shipped.scaling_setup_file, FACTORS, None, "m.osim", "out.osim")
    assert ET.parse(path).getroot().findtext("ScaleTool/mass") == "-1"


def test_setup_factor_keeps_every_digit(tmp_path, shipped):
    factors = dict(FACTORS, torso=0.1 + 0.2)
    path = tmp_path / "setup.xml"
    write_ik_scale_setup(path, shipped.scaling_setup_file, factors, None, "m.osim", "out.osim")
    assert read_setup_factors(path)["torso"] == (0.1 + 0.2,) * 3


@pytest.mark.parametrize("change, message", [
    (lambda f: f.pop("torso"), "factors given for"),
    (lambda f: f.update(head=1.0), "factors given for"),
    (lambda f: f.update(torso=0.0), "'torso': factor must be a positive number"),
    (lambda f: f.update(torso=float("nan")), "'torso': factor must be a positive number"),
])
def test_setup_refuses_bad_factors(tmp_path, shipped, change, message):
    factors = dict(FACTORS)
    change(factors)
    with pytest.raises(ValueError, match=message):
        write_ik_scale_setup(tmp_path / "s.xml", shipped.scaling_setup_file, factors, None, "m.osim", "out.osim")


@pytest.mark.parametrize("model_file, mass", [("dir/m.osim", None), ("m.osim", 0.0), ("m.osim", -70.0)])
def test_setup_refuses_paths_and_bad_mass(tmp_path, shipped, model_file, mass):
    with pytest.raises(ValueError, match="write_ik_scale_setup"):
        write_ik_scale_setup(tmp_path / "s.xml", shipped.scaling_setup_file, FACTORS, mass, model_file, "out.osim")


# --- the folder check -------------------------------------------------------------------------------------

def make_folder(tmp_path, record_change=None):
    """A model folder with a fake model and a record that names it."""
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / MODEL_FILE).write_bytes(b"<OpenSimDocument>scaled</OpenSimDocument>\n")
    record = valid_record(model_sha=sha256_file(folder / MODEL_FILE))
    if record_change:
        record_change(record)
    write_ik_scale_record(folder / RECORD_FILE, record)
    return folder


def test_folder_check_passes_and_returns_the_record(tmp_path, shipped):
    folder = make_folder(tmp_path)
    assert check_ik_scale_folder(folder, shipped) == read_ik_scale_record(folder / RECORD_FILE)


def test_folder_check_refuses_a_missing_or_invalid_record(tmp_path, shipped):
    folder = make_folder(tmp_path)
    (folder / RECORD_FILE).write_text('{"kind": "go2kin.ik_scale_record"}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"ik_scale\.json: <record>: not a valid record"):
        check_ik_scale_folder(folder, shipped)
    (folder / RECORD_FILE).unlink()
    with pytest.raises(ValueError, match=r"ik_scale\.json: <record>: not a valid record .*cannot be read"):
        check_ik_scale_folder(folder, shipped)


def test_folder_check_refuses_a_failed_record(tmp_path, shipped):
    folder = tmp_path / "model"
    folder.mkdir()
    write_ik_scale_record(folder / RECORD_FILE, failed_record())
    with pytest.raises(ValueError, match=r"ik_scale\.json: status: is 'failed', not 'completed'"):
        check_ik_scale_folder(folder, shipped)


def test_folder_check_refuses_another_binding(tmp_path, shipped):
    folder = make_folder(tmp_path, lambda r: r["binding"].update(name="other_binding"))
    with pytest.raises(ValueError, match="binding.name: is 'other_binding', the binding is 'halpe26_rlu2023'"):
        check_ik_scale_folder(folder, shipped)


def test_folder_check_refuses_another_kinematic_model(tmp_path, shipped):
    folder = make_folder(tmp_path, lambda r: r["inputs"]["kinematic_model"].update(sha256=SHA_A))
    with pytest.raises(ValueError, match=f"inputs.kinematic_model.sha256: is {SHA_A}, the model of binding"):
        check_ik_scale_folder(folder, shipped)


def test_folder_check_refuses_a_missing_model(tmp_path, shipped):
    folder = make_folder(tmp_path)
    (folder / MODEL_FILE).unlink()
    with pytest.raises(ValueError, match=r"model_scaled\.osim: <file>: missing"):
        check_ik_scale_folder(folder, shipped)


def test_folder_check_refuses_a_model_changed_by_one_byte(tmp_path, shipped):
    folder = make_folder(tmp_path)
    data = bytearray((folder / MODEL_FILE).read_bytes())
    data[20] ^= 1
    (folder / MODEL_FILE).write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"model_scaled\.osim: SHA-256: is [0-9a-f]{64}, ik_scale\.json says"):
        check_ik_scale_folder(folder, shipped)
