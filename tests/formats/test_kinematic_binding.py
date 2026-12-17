import json
import re
import xml.etree.ElementTree as ET

import pytest

from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.kinematic_binding import (
    CoordinateTask,
    Marker,
    MarkerTask,
    Measurement,
    binding_json_from_dict,
    check_binding_against_pose,
    find_kinematic_binding,
    load_kinematic_binding,
    read_ik_setup,
    read_markers,
    read_model_names,
    read_scaling_setup,
)
from go2kin_core.formats.model_facts import find_model_facts
from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt
from go2kin_core.formats.run_record import read_run_record

POSE_SHA = "21bdaefd1a9b7934160987e754d8eca191bc44cccbfa3ba2ef71142c6dd05a9a"   # RTMPose-x HALPE_26 facts
SHIPPED = "halpe26_rlu2023"

# ---- a toy binding: 3 bodies, 4 coordinates, 4 markers, 2 measurements, 5 IK tasks -------------

TOY_OSIM = """<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <Model name="toy">
    <BodySet name="bodyset">
      <objects>
        <Body name="base" />
        <Body name="link_a" />
        <Body name="link_b" />
      </objects>
    </BodySet>
    <JointSet name="jointset">
      <objects>
        <CustomJoint name="ground_base">
          <coordinates>
            <Coordinate name="base_tx" />
            <Coordinate name="base_ty" />
          </coordinates>
        </CustomJoint>
        <PinJoint name="base_a">
          <coordinates>
            <Coordinate name="angle_a" />
          </coordinates>
        </PinJoint>
        <PinJoint name="a_b">
          <coordinates>
            <Coordinate name="angle_b" />
          </coordinates>
        </PinJoint>
      </objects>
    </JointSet>
  </Model>
</OpenSimDocument>
"""

TOY_MARKERS = {"p0": "base", "p1": "base", "p2": "link_a", "p3": "link_b"}


def marker_xml(name, body, location="0.1 -0.2 0.3", fixed="true"):
    return (f'<Marker name="{name}"><socket_parent_frame>/bodyset/{body}</socket_parent_frame>'
            f"<location>{location}</location><fixed>{fixed}</fixed></Marker>")


def markers_file(markers):
    """markers: list of marker_xml strings."""
    return ('<?xml version="1.0" encoding="UTF-8" ?>\n<OpenSimDocument Version="40000">\n'
            '<MarkerSet name="markerset"><objects>\n' + "\n".join(markers) +
            "\n</objects><groups /></MarkerSet>\n</OpenSimDocument>\n")


def measurement_xml(name, pairs, bodies):
    pair_xml = "".join(f"<MarkerPair><markers> {a} {b}</markers></MarkerPair>" for a, b in pairs)
    body_xml = "".join(f'<BodyScale name="{b}"><axes> X Y Z</axes></BodyScale>' for b in bodies)
    return (f'<Measurement name="{name}"><apply>true</apply>'
            f"<MarkerPairSet><objects>{pair_xml}</objects><groups /></MarkerPairSet>"
            f"<BodyScaleSet><objects>{body_xml}</objects><groups /></BodyScaleSet></Measurement>")


def scaling_file(measurements, placer_apply="false"):
    return ('<?xml version="1.0" encoding="UTF-8" ?>\n<OpenSimDocument Version="40500">\n'
            '<ScaleTool name="toy"><mass>-1</mass><GenericModelMaker><model_file>toy.osim</model_file>'
            "<marker_set_file>markers.xml</marker_set_file></GenericModelMaker>\n"
            "<ModelScaler><apply>true</apply><MeasurementSet><objects>\n" + "\n".join(measurements) +
            "\n</objects><groups /></MeasurementSet></ModelScaler>\n"
            f"<MarkerPlacer><apply>{placer_apply}</apply></MarkerPlacer>\n</ScaleTool>\n</OpenSimDocument>\n")


def marker_task_xml(name, weight="1"):
    return f'<IKMarkerTask name="{name}"><apply>true</apply><weight>{weight}</weight></IKMarkerTask>'


def coordinate_task_xml(name, weight="0.5", value_type="manual_value", value="0.25"):
    return (f'<IKCoordinateTask name="{name}"><apply>true</apply><weight>{weight}</weight>'
            f"<value_type>{value_type}</value_type><value>{value}</value></IKCoordinateTask>")


def ik_file(tasks):
    return ('<?xml version="1.0" encoding="UTF-8" ?>\n<OpenSimDocument Version="40500">\n'
            "<InverseKinematicsTool><model_file>Unassigned</model_file><IKTaskSet><objects>\n" +
            "\n".join(tasks) + "\n</objects><groups /></IKTaskSet></InverseKinematicsTool>\n</OpenSimDocument>\n")


TOY_MEASUREMENTS = [("trunk", [("p0", "p1")], ["base"]), ("limb", [("p1", "p2"), ("p2", "p3")], ["link_a", "link_b"])]


def toy_binding_json(sha256):
    return {
        "schema_version": "0.1",
        "kind": "go2kin.kinematic_binding",
        "name": "toy_binding",
        "keypoint_set": "TOY_6",
        "kinematic_model": {"file": "toy.osim", "sha256": sha256, "source": "written by the test"},
        "files": {"markers": "markers.xml", "scaling_setup": "scaling_setup.xml", "ik_setup": "ik_setup.xml"},
        "ik_keypoints": ["p0", "p1", "p2", "p3"],
        "keypoints_without_task": {"value": ["q0", "q1"], "source": "the toy model has nothing for them"},
        "keypoint_locations_source": "made up",
    }


def write_toy_binding(folder, markers=None, measurements=None, tasks=None, osim=TOY_OSIM, placer_apply="false"):
    """Write a valid toy binding folder (or one with the given parts replaced) and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    if markers is None:
        markers = [marker_xml(n, b) for n, b in TOY_MARKERS.items()]
    if measurements is None:
        measurements = [measurement_xml(*m) for m in TOY_MEASUREMENTS]
    if tasks is None:
        tasks = [marker_task_xml(n) for n in TOY_MARKERS] + [coordinate_task_xml("angle_a")]
    (folder / "toy.osim").write_text(osim, encoding="utf-8")
    (folder / "markers.xml").write_text(markers_file(markers), encoding="utf-8")
    (folder / "scaling_setup.xml").write_text(scaling_file(measurements, placer_apply), encoding="utf-8")
    (folder / "ik_setup.xml").write_text(ik_file(tasks), encoding="utf-8")
    write_binding_json(folder, toy_binding_json(sha256_file(folder / "toy.osim")))
    return folder


def write_binding_json(folder, d):
    (folder / "binding.json").write_text(json.dumps(d, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---- the toy binding loads -----------------------------------------------------------------------

def test_toy_binding_loads(tmp_path):
    folder = write_toy_binding(tmp_path / "toy")
    b = load_kinematic_binding(folder)
    assert b.name == "toy_binding" and b.keypoint_set == "TOY_6"
    assert b.folder == folder.resolve() and b.folder.is_absolute()
    assert b.model_file == folder.resolve() / "toy.osim"
    assert b.markers_file.name == "markers.xml" and b.ik_setup_file.name == "ik_setup.xml"
    assert b.ik_keypoints == ["p0", "p1", "p2", "p3"]
    assert b.keypoints_without_task == ["q0", "q1"]
    assert b.model_bodies == ["base", "link_a", "link_b"]
    assert b.model_coordinates == ["base_tx", "base_ty", "angle_a", "angle_b"]
    assert b.markers[2] == Marker(name="p2", body="link_a", location=(0.1, -0.2, 0.3), fixed=True)
    assert b.measurements == [Measurement("trunk", [("p0", "p1")], ["base"]),
                              Measurement("limb", [("p1", "p2"), ("p2", "p3")], ["link_a", "link_b"])]
    assert b.marker_placer_apply is False
    assert b.marker_tasks == [MarkerTask(n, 1.0) for n in TOY_MARKERS]
    assert b.coordinate_tasks == [CoordinateTask("angle_a", 0.5, "manual_value", 0.25)]
    assert b.data["kind"] == "go2kin.kinematic_binding"


def test_readers_on_toy_files(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", placer_apply="true")
    assert read_model_names(folder / "toy.osim") == (["base", "link_a", "link_b"],
                                                     ["base_tx", "base_ty", "angle_a", "angle_b"])
    assert [m.name for m in read_markers(folder / "markers.xml")] == ["p0", "p1", "p2", "p3"]
    measurements, apply = read_scaling_setup(folder / "scaling_setup.xml")
    assert len(measurements) == 2 and apply is True
    marker_tasks, coordinate_tasks = read_ik_setup(folder / "ik_setup.xml")
    assert len(marker_tasks) == 4 and len(coordinate_tasks) == 1


# ---- binding.json validation ---------------------------------------------------------------------

def _valid_dict():
    return toy_binding_json("a" * 64)


def test_valid_binding_json():
    d = _valid_dict()
    assert binding_json_from_dict(d) is d


@pytest.mark.parametrize("edit, message", [
    (lambda d: d.pop("files"), "files: missing required field"),
    (lambda d: d.update(extra=1), "extra: unknown field"),
    (lambda d: d["kinematic_model"].update(url="x"), "kinematic_model.url: unknown field"),
    (lambda d: d["files"].pop("ik_setup"), "files.ik_setup: missing required field"),
    (lambda d: d.update(kind="go2kin.model_facts"), "kind: expected 'go2kin.kinematic_binding'"),
    (lambda d: d.update(schema_version="0.2"), "schema_version: unknown version '0.2'"),
    (lambda d: d.update(name=""), "name: expected a non-empty string"),
    (lambda d: d.update(keypoint_set="  "), "keypoint_set: expected a non-empty string"),
    (lambda d: d.update(keypoint_locations_source=3), "keypoint_locations_source: expected a string"),
    (lambda d: d["kinematic_model"].update(source=""), "kinematic_model.source: expected a non-empty string"),
    (lambda d: d["kinematic_model"].update(sha256="A" * 64), "kinematic_model.sha256: expected 64 lower-case"),
    (lambda d: d["kinematic_model"].update(sha256="abc"), "kinematic_model.sha256: expected 64 lower-case"),
    (lambda d: d["files"].update(markers="sub/markers.xml"), "files.markers: expected a bare file name"),
    (lambda d: d["files"].update(ik_setup="C:ik_setup.xml"), "files.ik_setup: expected a bare file name"),
    (lambda d: d["kinematic_model"].update(file="..\\toy.osim"), "kinematic_model.file: expected a bare file name"),
    (lambda d: d.update(ik_keypoints=[]), "ik_keypoints: expected a non-empty list of keypoint names"),
    (lambda d: d.update(ik_keypoints="p0"), "ik_keypoints: expected a non-empty list of keypoint names"),
    (lambda d: d.update(ik_keypoints=["p0", ""]), r"ik_keypoints\[1\]: expected a non-empty string"),
    (lambda d: d.update(ik_keypoints=["p0", "p1", "p0"]), "ik_keypoints: name 'p0' is repeated"),
    (lambda d: d["keypoints_without_task"].update(value=["q0", "q0"]),
     "keypoints_without_task.value: name 'q0' is repeated"),
    (lambda d: d["keypoints_without_task"].update(value=["q0", "p2"]),
     "keypoints_without_task.value: name 'p2' is also in ik_keypoints"),
    (lambda d: d["keypoints_without_task"].pop("source"), "keypoints_without_task.source: missing required field"),
    (lambda d: d.update(keypoints_without_task=["q0"]), "keypoints_without_task: expected an object"),
])
def test_binding_json_rules(edit, message):
    d = _valid_dict()
    edit(d)
    with pytest.raises(ValueError, match=message):
        binding_json_from_dict(d)


def test_keypoints_without_task_may_be_empty():
    d = _valid_dict()
    d["keypoints_without_task"]["value"] = []
    binding_json_from_dict(d)


def test_binding_json_error_names_the_file(tmp_path):
    folder = write_toy_binding(tmp_path / "toy")
    d = read_json(folder / "binding.json")
    d["ik_keypoints"] = ["p0", "p0"]
    write_binding_json(folder, d)
    with pytest.raises(ValueError) as info:
        load_kinematic_binding(folder)
    assert str(folder.resolve() / "binding.json") in str(info.value)
    assert "ik_keypoints: name 'p0' is repeated" in str(info.value)


def test_binding_json_not_json(tmp_path):
    folder = write_toy_binding(tmp_path / "toy")
    (folder / "binding.json").write_text("{ not json", encoding="utf-8")
    with pytest.raises(ValueError, match=r"binding\.json: <json>: not valid JSON"):
        load_kinematic_binding(folder)


# ---- the OpenSim files: malformed XML, missing elements, missing files -----------------------------

@pytest.mark.parametrize("file_name", ["toy.osim", "markers.xml", "scaling_setup.xml", "ik_setup.xml"])
def test_malformed_xml_names_the_file(tmp_path, file_name):
    folder = write_toy_binding(tmp_path / "toy")
    path = folder / file_name
    path.write_text(path.read_text(encoding="utf-8").replace("</objects>", "</object>", 1), encoding="utf-8")
    if file_name == "toy.osim":          # keep rule 1 out of the way: the hash follows the edited file
        d = read_json(folder / "binding.json")
        d["kinematic_model"]["sha256"] = sha256_file(path)
        write_binding_json(folder, d)
    with pytest.raises(ValueError) as info:
        load_kinematic_binding(folder)
    assert f"{path.resolve()}: <xml>: not well-formed XML" in str(info.value)


@pytest.mark.parametrize("file_name", ["toy.osim", "markers.xml", "scaling_setup.xml", "ik_setup.xml", "binding.json"])
def test_missing_file_names_the_file(tmp_path, file_name):
    folder = write_toy_binding(tmp_path / "toy")
    (folder / file_name).unlink()
    with pytest.raises(ValueError) as info:
        load_kinematic_binding(folder)
    assert f"{(folder / file_name).resolve()}: <file>: cannot be read" in str(info.value)


def test_marker_without_parent_frame(tmp_path):
    markers = [marker_xml(n, b) for n, b in TOY_MARKERS.items()]
    markers[1] = '<Marker name="p1"><location>0 0 0</location><fixed>true</fixed></Marker>'
    folder = write_toy_binding(tmp_path / "toy", markers=markers)
    with pytest.raises(ValueError) as info:
        load_kinematic_binding(folder)
    message = str(info.value)
    assert str(folder.resolve() / "markers.xml") in message
    assert "MarkerSet/objects/Marker[p1]/socket_parent_frame: missing element" in message


def test_marker_parent_not_a_body_path(tmp_path):
    markers = [marker_xml(n, b) for n, b in TOY_MARKERS.items()]
    markers[0] = markers[0].replace("/bodyset/base", "/bodyset/base/offset_frame")
    folder = write_toy_binding(tmp_path / "toy", markers=markers)
    with pytest.raises(ValueError, match=r"Marker\[p0\]/socket_parent_frame: expected /bodyset/<body>"):
        load_kinematic_binding(folder)


@pytest.mark.parametrize("location, problem", [("0 0", "expected 3 numbers, got 2"),
                                               ("0 x 0", "expected a number, got 'x'"),
                                               ("0 nan 0", "expected a finite number")])
def test_marker_bad_location(tmp_path, location, problem):
    markers = [marker_xml(n, b) for n, b in TOY_MARKERS.items()]
    markers[3] = marker_xml("p3", "link_b", location=location)
    folder = write_toy_binding(tmp_path / "toy", markers=markers)
    with pytest.raises(ValueError, match=rf"Marker\[p3\]/location: {problem}"):
        load_kinematic_binding(folder)


def test_marker_bad_fixed_flag(tmp_path):
    markers = [marker_xml(n, b) for n, b in TOY_MARKERS.items()]
    markers[3] = marker_xml("p3", "link_b", fixed="yes")
    folder = write_toy_binding(tmp_path / "toy", markers=markers)
    with pytest.raises(ValueError, match=r"Marker\[p3\]/fixed: expected true or false, got 'yes'"):
        load_kinematic_binding(folder)


def test_coordinate_task_without_weight(tmp_path):
    tasks = [marker_task_xml(n) for n in TOY_MARKERS]
    tasks.append('<IKCoordinateTask name="angle_a"><value_type>manual_value</value_type><value>0</value>'
                 "</IKCoordinateTask>")
    folder = write_toy_binding(tmp_path / "toy", tasks=tasks)
    with pytest.raises(ValueError) as info:
        load_kinematic_binding(folder)
    message = str(info.value)
    assert str(folder.resolve() / "ik_setup.xml") in message
    assert "IKTaskSet/objects/IKCoordinateTask[angle_a]/weight: missing element" in message


def test_unknown_ik_task(tmp_path):
    tasks = [marker_task_xml(n) for n in TOY_MARKERS] + ['<IKOtherTask name="z"><weight>1</weight></IKOtherTask>']
    folder = write_toy_binding(tmp_path / "toy", tasks=tasks)
    with pytest.raises(ValueError, match=r"IKOtherTask\[z\]: unknown task"):
        load_kinematic_binding(folder)


def test_pair_without_two_markers(tmp_path):
    measurements = [measurement_xml(*m) for m in TOY_MEASUREMENTS]
    measurements[0] = measurement_xml("trunk", [("p0", "p1")], ["base"]).replace(" p0 p1", " p0 p1 p2")
    folder = write_toy_binding(tmp_path / "toy", measurements=measurements)
    with pytest.raises(ValueError) as info:
        load_kinematic_binding(folder)
    message = str(info.value)
    assert str(folder.resolve() / "scaling_setup.xml") in message
    assert "Measurement[trunk]/MarkerPairSet/objects/MarkerPair[0]/markers: expected two marker names" in message


def test_scaling_setup_without_marker_placer(tmp_path):
    folder = write_toy_binding(tmp_path / "toy")
    path = folder / "scaling_setup.xml"
    path.write_text(path.read_text(encoding="utf-8").replace("<MarkerPlacer><apply>false</apply></MarkerPlacer>", ""),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="ScaleTool/MarkerPlacer/apply: missing element"):
        load_kinematic_binding(folder)


def test_model_without_jointset(tmp_path):
    osim = re.sub(r"<JointSet.*</JointSet>", "", TOY_OSIM, flags=re.S)
    folder = write_toy_binding(tmp_path / "toy", osim=osim)
    with pytest.raises(ValueError, match="OpenSimDocument/Model/JointSet/objects: missing element"):
        load_kinematic_binding(folder)


def test_find_unknown_binding():
    with pytest.raises(ValueError, match="no kinematic binding named 'nope'.*unknown binding"):
        find_kinematic_binding("nope")


# ---- the binding against itself: one test per rule, each breaking exactly that rule -------------------

def _refused(folder):
    """The message of the ValueError raised when loading the folder."""
    with pytest.raises(ValueError) as info:
        load_kinematic_binding(folder)
    return str(info.value)


def _toy_markers(**replace):
    """Marker XML strings of the toy set; replace maps a name to its new XML, or None to drop it."""
    out = []
    for name, body in TOY_MARKERS.items():
        if name in replace:
            if replace[name] is not None:
                out.append(replace[name])
        else:
            out.append(marker_xml(name, body))
    return out


def test_rule1_model_hash(tmp_path):
    folder = write_toy_binding(tmp_path / "toy")
    path = folder / "toy.osim"
    path.write_bytes(path.read_bytes().replace(b'name="toy"', b'name="toY"'))   # one byte changed
    message = _refused(folder)
    assert message.startswith("kinematic binding 'toy_binding': toy.osim: SHA-256: is ")
    assert "binding.json says" in message


def test_rule2_marker_not_in_ik_keypoints(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", markers=_toy_markers() + [marker_xml("p9", "link_a")])
    assert _refused(folder) == ("kinematic binding 'toy_binding': markers.xml: marker 'p9': "
                                "is not in ik_keypoints of binding.json")


def test_rule2_marker_missing(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", markers=_toy_markers(p2=None))
    assert _refused(folder) == ("kinematic binding 'toy_binding': markers.xml: marker 'p2': "
                                "is missing: 'p2' is in ik_keypoints of binding.json")


def test_rule2_marker_repeated(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", markers=_toy_markers() + [marker_xml("p1", "base")])
    assert _refused(folder) == "kinematic binding 'toy_binding': markers.xml: marker 'p1': is repeated"


def test_rule2_parent_body_not_in_model(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", markers=_toy_markers(p3=marker_xml("p3", "link_c")))
    assert _refused(folder) == ("kinematic binding 'toy_binding': markers.xml: marker 'p3': "
                                "parent body 'link_c' is not a body of toy.osim")


def _toy_measurements(trunk_pairs=(("p0", "p1"),), trunk_bodies=("base",), limb_bodies=("link_a", "link_b")):
    return [measurement_xml("trunk", list(trunk_pairs), list(trunk_bodies)),
            measurement_xml("limb", [("p1", "p2"), ("p2", "p3")], list(limb_bodies))]


def test_rule3_pair_with_one_marker_twice(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", measurements=_toy_measurements(trunk_pairs=[("p0", "p0")]))
    assert _refused(folder) == ("kinematic binding 'toy_binding': scaling_setup.xml: "
                                "measurement 'trunk': pair (p0, p0): uses the same marker twice")


def test_rule3_pair_with_unknown_marker(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", measurements=_toy_measurements(trunk_pairs=[("p0", "q0")]))
    assert _refused(folder) == ("kinematic binding 'toy_binding': scaling_setup.xml: "
                                "measurement 'trunk': pair (p0, q0): marker 'q0' is not a marker of markers.xml")


def test_rule3_scaled_body_not_in_model(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", measurements=_toy_measurements(trunk_bodies=["base", "head"]))
    assert _refused(folder) == ("kinematic binding 'toy_binding': scaling_setup.xml: "
                                "measurement 'trunk': body 'head': is not a body of toy.osim")


def test_rule3_body_scaled_twice(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", measurements=_toy_measurements(trunk_bodies=["base", "link_a"]))
    assert _refused(folder) == ("kinematic binding 'toy_binding': scaling_setup.xml: body 'link_a': "
                                "is scaled by 2 measurements: ['trunk', 'limb']")


def test_rule3_body_not_scaled(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", measurements=_toy_measurements(limb_bodies=["link_a"]))
    assert _refused(folder) == ("kinematic binding 'toy_binding': scaling_setup.xml: body 'link_b': "
                                "is scaled by no measurement")


def _toy_tasks(marker_names=tuple(TOY_MARKERS), coordinate="angle_a"):
    return [marker_task_xml(n) for n in marker_names] + [coordinate_task_xml(coordinate)]


def test_rule4_marker_task_for_unknown_marker(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", tasks=_toy_tasks(marker_names=list(TOY_MARKERS) + ["q1"]))
    assert _refused(folder) == ("kinematic binding 'toy_binding': ik_setup.xml: marker task 'q1': "
                                "names no marker of markers.xml")


def test_rule4_marker_without_task(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", tasks=_toy_tasks(marker_names=["p0", "p1", "p3"]))
    assert _refused(folder) == "kinematic binding 'toy_binding': ik_setup.xml: marker 'p2': has no marker task"


def test_rule4_marker_with_two_tasks(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", tasks=_toy_tasks(marker_names=list(TOY_MARKERS) + ["p0"]))
    assert _refused(folder) == "kinematic binding 'toy_binding': ik_setup.xml: marker 'p0': has 2 marker tasks"


def test_rule4_coordinate_task_for_unknown_coordinate(tmp_path):
    folder = write_toy_binding(tmp_path / "toy", tasks=_toy_tasks(coordinate="angle_c"))
    assert _refused(folder) == ("kinematic binding 'toy_binding': ik_setup.xml: coordinate task 'angle_c': "
                                "is not a coordinate of toy.osim")


# ---- the binding against pose data ---------------------------------------------------------------

TOY_POSE_NAMES = ["q0", "p0", "p1", "q1", "p2", "p3"]


def test_against_pose_passes(tmp_path):
    binding = load_kinematic_binding(write_toy_binding(tmp_path / "toy"))
    check_binding_against_pose(binding, "TOY_6", TOY_POSE_NAMES)


def test_rule5_keypoint_set(tmp_path):
    binding = load_kinematic_binding(write_toy_binding(tmp_path / "toy"))
    with pytest.raises(ValueError) as info:
        check_binding_against_pose(binding, "TOY_7", TOY_POSE_NAMES)
    assert str(info.value) == ("kinematic binding 'toy_binding': binding.json: keypoint_set: "
                               "'TOY_6' does not match the pose model's 'TOY_7'")


def test_rule6_ik_keypoint_not_in_pose_file(tmp_path):
    binding = load_kinematic_binding(write_toy_binding(tmp_path / "toy"))
    with pytest.raises(ValueError) as info:
        check_binding_against_pose(binding, "TOY_6", ["q0", "p0", "p1", "q1", "p3"])
    assert str(info.value) == ("kinematic binding 'toy_binding': binding.json: ik_keypoints: 'p2': "
                               "is not a keypoint of the pose file")


def test_rule6_pose_keypoint_unknown_to_binding(tmp_path):
    binding = load_kinematic_binding(write_toy_binding(tmp_path / "toy"))
    with pytest.raises(ValueError) as info:
        check_binding_against_pose(binding, "TOY_6", TOY_POSE_NAMES + ["r0"])
    assert str(info.value) == ("kinematic binding 'toy_binding': binding.json: keypoint 'r0' of the pose file: "
                               "is in neither ik_keypoints nor keypoints_without_task")


def test_rule6_head_keypoints_need_not_be_in_pose_file(tmp_path):
    # keypoints_without_task may be absent from the pose file: they are not used
    binding = load_kinematic_binding(write_toy_binding(tmp_path / "toy"))
    check_binding_against_pose(binding, "TOY_6", ["p0", "p1", "p2", "p3"])


# ---- the shipped binding -------------------------------------------------------------------------

MARKER_BODIES = {
    "neck": "torso", "left_shoulder": "torso", "right_shoulder": "torso",
    "left_elbow": "humerus_l", "right_elbow": "humerus_r", "left_wrist": "radius_l", "right_wrist": "radius_r",
    "hip": "pelvis", "left_hip": "pelvis", "right_hip": "pelvis",
    "left_knee": "femur_l", "right_knee": "femur_r", "left_ankle": "tibia_l", "right_ankle": "tibia_r",
    "left_big_toe": "toes_l", "left_small_toe": "toes_l", "left_heel": "calcn_l",
    "right_big_toe": "toes_r", "right_small_toe": "toes_r", "right_heel": "calcn_r",
}
MEASUREMENT_BODIES = {
    "torso": ["torso"],
    "arm": ["humerus_r", "humerus_l"],
    "forearm": ["ulna_r", "radius_r", "hand_r", "ulna_l", "radius_l", "hand_l"],
    "thigh": ["femur_r", "patella_r", "femur_l", "patella_l"],
    "shank": ["tibia_r", "tibia_l"],
    "foot": ["talus_r", "calcn_r", "toes_r", "talus_l", "calcn_l", "toes_l"],
    "pelvis": ["pelvis"],
}


@pytest.fixture(scope="module")
def shipped():
    return find_kinematic_binding(SHIPPED)


def test_shipped_binding_loads(shipped):
    assert shipped.name == SHIPPED
    assert shipped.folder.is_dir() and shipped.folder.is_absolute()
    assert shipped.model_file.name == "RajagopalLaiUhlrich2023.osim"
    assert sha256_file(shipped.model_file) == shipped.data["kinematic_model"]["sha256"] == (
        "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec")


def test_shipped_model_bodies_and_coordinates(shipped):
    assert len(shipped.model_bodies) == 22
    assert len(shipped.model_coordinates) == 39
    assert "lumbar_extension" in shipped.model_coordinates


def test_shipped_markers(shipped):
    assert {m.name: m.body for m in shipped.markers} == MARKER_BODIES
    assert len(shipped.markers) == 20
    assert all(m.fixed for m in shipped.markers)


def test_shipped_keypoints_match_the_pose_model(shipped):
    facts = find_model_facts(POSE_SHA).data
    assert shipped.keypoint_set == facts["keypoint_set"] == "HALPE_26"
    names = facts["keypoint_names"]["value"]
    assert set(shipped.ik_keypoints) | set(shipped.keypoints_without_task) == set(names)
    assert len(shipped.ik_keypoints) + len(shipped.keypoints_without_task) == len(names)
    assert shipped.keypoints_without_task == ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "head"]
    check_binding_against_pose(shipped, facts["keypoint_set"], names)


def test_shipped_scaling_setup(shipped):
    assert {m.name: m.bodies for m in shipped.measurements} == MEASUREMENT_BODIES
    assert sum(len(m.pairs) for m in shipped.measurements) == 13
    assert shipped.marker_placer_apply is False


def test_shipped_ik_setup(shipped):
    assert sorted(t.name for t in shipped.marker_tasks) == sorted(MARKER_BODIES)
    assert all(t.weight == 1.0 for t in shipped.marker_tasks)
    assert shipped.coordinate_tasks == [CoordinateTask("lumbar_extension", 0.1, "default_value", 0.0)]


REGRESSION_TRIALS = ["walk_001", "walk_multiperson_001", "P01_test_new_sync", "P01_180COD_001", "MTC_footy_mark_002"]
REGRESSION_RUN = "pose2d_interval4_boxfix"


@pytest.mark.regression
@pytest.mark.parametrize("trial", REGRESSION_TRIALS)
def test_shipped_binding_against_regression_pose_data(shipped, regression_dir, trial):
    run = regression_dir / trial / "runs" / REGRESSION_RUN
    keypoint_set = read_run_record(run / "records" / "pose2d.json").models["pose"]["keypoint_set"]
    names = read_pose3d_filt(run / "pose3d_filt.h5").keypoint_names
    assert len(names) == 26
    check_binding_against_pose(shipped, keypoint_set, names)


FILE_TAG = re.compile(r"(_file|results_directory)$")
ABSOLUTE_PATH = re.compile(r"(^|\s)([A-Za-z]:[\\/]|\\\\|/(?!bodyset/))")


@pytest.mark.parametrize("file_key", ["markers", "scaling_setup", "ik_setup"])
def test_shipped_xml_has_no_absolute_path(shipped, file_key):
    root = ET.parse(shipped.folder / shipped.data["files"][file_key]).getroot()
    for el in root.iter():
        text = (el.text or "").strip()
        if FILE_TAG.search(el.tag):
            assert text in ("Unassigned", "./") or re.fullmatch(r"[\w.-]+", text), (el.tag, text)
        if el.tag != "socket_parent_frame":        # /bodyset/<body> is a component path, not a file path
            assert not ABSOLUTE_PATH.search(text), (el.tag, text)
