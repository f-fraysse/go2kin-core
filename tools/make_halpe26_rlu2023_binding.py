"""Make the OpenSim files of the halpe26_rlu2023 kinematic binding from the September files.

Reads, from SOURCE_DIR (read only):
    RajagopalLaiUhlrich2023.osim              copied byte for byte (its SHA-256 is checked)
    Markers_Halpe26_RLU2023_P2Sall.xml        -> markers.xml
    Scaling_Setup_RLU2023_Halpe26.xml         -> scaling_setup.xml
    IK_Setup_RLU2023_Halpe26.xml              -> ik_setup.xml
and writes the four files to OUTPUT_DIR. binding.json, CHANGELOG.md and LICENSE_Pose2Sim.txt
are written by hand, not by this script.

The script makes exactly these changes and no other. Session 9d prompt, Step 2:
1. Markers Nose and Head are removed, with every pair, task and marker-placer task that names them.
2. The 20 remaining markers are renamed to the core's keypoint names (RENAME below); locations,
   parent bodies and fixed flags are unchanged.
3. scaling_setup.xml: model_file and marker_set_file are the folder's own file names; the subject
   mass is -1 (OpenSim then leaves the mass unscaled); the marker placer has apply false; the
   marker data and output file paths are Unassigned.
4. ik_setup.xml: the 20 marker tasks have weight 1; the coordinate task lumbar_extension is kept
   as it is (towards 0, weight 0.1); the model, marker data and output file paths are Unassigned.
Session 9e prompt, Step 2:
5. markers.xml: the root comment no longer mentions the head markers (HEAD_CLAUSE is removed).
6. scaling_setup.xml: the ScaleTool is named after the binding (TOOL_NAME).
7. scaling_setup.xml: the manual Scale entries (all at apply false) are removed, and scaling_order
   is "measurements".
XML comments are kept. The files are written as UTF-8 with LF line endings.

Usage (in the go2kin-core env):
    python tools/make_halpe26_rlu2023_binding.py <SOURCE_DIR> <OUTPUT_DIR>
"""

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from go2kin_core.formats.hashing import sha256_file

MODEL_FILE = "RajagopalLaiUhlrich2023.osim"
# opensim-org/opensim-models, Models/Rajagopal/, commit d9b05d470b1a481c222372c85b75772faf8f7792
MODEL_SHA256 = "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec"
SOURCES = {
    "markers.xml": "Markers_Halpe26_RLU2023_P2Sall.xml",
    "scaling_setup.xml": "Scaling_Setup_RLU2023_Halpe26.xml",
    "ik_setup.xml": "IK_Setup_RLU2023_Halpe26.xml",
}
DROPPED = ("Nose", "Head")
RENAME = {
    "Neck": "neck", "LShoulder": "left_shoulder", "RShoulder": "right_shoulder",
    "LElbow": "left_elbow", "RElbow": "right_elbow", "LWrist": "left_wrist", "RWrist": "right_wrist",
    "Hip": "hip", "LHip": "left_hip", "RHip": "right_hip", "LKnee": "left_knee", "RKnee": "right_knee",
    "LAnkle": "left_ankle", "RAnkle": "right_ankle", "LBigToe": "left_big_toe",
    "LSmallToe": "left_small_toe", "LHeel": "left_heel", "RBigToe": "right_big_toe",
    "RSmallToe": "right_small_toe", "RHeel": "right_heel",
}
UNASSIGNED = "Unassigned"   # OpenSim's value for "no file"
IK_MARKER_WEIGHT = "1"      # session 9d prompt, Step 2, change 4
HEAD_CLAUSE = "; head markers re-expressed on torso"   # session 9e prompt, Step 2, change 5
TOOL_NAME = "halpe26_rlu2023"                          # session 9e prompt, Step 2, change 6
SCALING_ORDER = " measurements"                        # session 9e prompt, Step 2, change 7


def parse(path):
    """Parse an XML file, keeping its comments."""
    return ET.parse(path, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))


def write(tree, path):
    """Write the tree as UTF-8 with an XML declaration and LF line endings."""
    data = ET.tostring(tree.getroot(), encoding="UTF-8", xml_declaration=True)
    Path(path).write_bytes(data.replace(b"\r\n", b"\n") + b"\n")


def find_one(root, path):
    """The single element at `path` under root; exits if there is none."""
    el = root.find(path)
    if el is None:
        sys.exit(f"element {path} not found")
    return el


def drop_and_rename(container_iter, tag):
    """In every container, remove the <tag name=Nose|Head> children and rename the others."""
    for container in container_iter:
        for el in list(container):
            if el.tag != tag:
                continue
            name = el.get("name")
            if name in DROPPED:
                container.remove(el)
            elif name in RENAME:
                el.set("name", RENAME[name])
            else:
                sys.exit(f"<{tag} name={name!r}> is neither dropped nor renamed")


def make_markers(src, dst):
    tree = parse(src)
    root = tree.getroot()
    names = [m.get("name") for m in root.iter("Marker")]
    if sorted(names) != sorted(list(DROPPED) + list(RENAME)):
        sys.exit(f"{src}: unexpected markers {names}")
    drop_and_rename(root.iter("objects"), "Marker")
    comments = [el for el in root if el.tag is ET.Comment]
    if len(comments) != 1 or HEAD_CLAUSE not in comments[0].text:
        sys.exit(f"{src}: expected one root comment holding {HEAD_CLAUSE!r}")
    comments[0].text = comments[0].text.replace(HEAD_CLAUSE, "")
    write(tree, dst)


def make_scaling_setup(src, dst, markers_name):
    tree = parse(src)
    root = tree.getroot()
    st = find_one(root, "ScaleTool")
    st.set("name", TOOL_NAME)
    find_one(st, "ModelScaler/scaling_order").text = SCALING_ORDER
    scales = find_one(st, "ModelScaler/ScaleSet/objects")
    for scale in list(scales):
        if scale.tag is ET.Comment:
            continue
        if scale.tag != "Scale" or find_one(scale, "apply").text.strip().lower() != "false":
            sys.exit(f"{src}: a manual scale is not a Scale at apply false: <{scale.tag}>")
        scales.remove(scale)
    if len(scales) == 0:
        scales.text = None                                # written as <objects />
    for mk in st.iter("markers"):                         # marker pairs
        names = mk.text.split()
        if set(names) & set(DROPPED):
            # the September setup has no pair naming Nose or Head; removing one would change a measurement
            sys.exit(f"{src}: a marker pair names a dropped marker: {names}")
        mk.text = " " + " ".join(RENAME[n] for n in names)
    drop_and_rename(st.iter("objects"), "IKMarkerTask")   # marker-placer tasks
    find_one(st, "mass").text = "-1"
    find_one(st, "GenericModelMaker/model_file").text = MODEL_FILE
    find_one(st, "GenericModelMaker/marker_set_file").text = markers_name
    find_one(st, "MarkerPlacer/apply").text = "false"
    for path in ("ModelScaler/marker_file", "ModelScaler/output_model_file", "ModelScaler/output_scale_file",
                 "MarkerPlacer/marker_file", "MarkerPlacer/coordinate_file", "MarkerPlacer/output_motion_file",
                 "MarkerPlacer/output_model_file", "MarkerPlacer/output_marker_file"):
        find_one(st, path).text = UNASSIGNED
    write(tree, dst)


def make_ik_setup(src, dst):
    tree = parse(src)
    root = tree.getroot()
    ik = find_one(root, "InverseKinematicsTool")
    drop_and_rename(ik.iter("objects"), "IKMarkerTask")
    for task in ik.iter("IKMarkerTask"):
        find_one(task, "weight").text = IK_MARKER_WEIGHT
    coordinate_tasks = [t.get("name") for t in ik.iter("IKCoordinateTask")]
    if coordinate_tasks != ["lumbar_extension"]:
        sys.exit(f"{src}: expected the single coordinate task lumbar_extension, got {coordinate_tasks}")
    for path in ("model_file", "marker_file", "output_motion_file", "coordinate_file"):
        find_one(ik, path).text = UNASSIGNED
    write(tree, dst)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_dir", type=Path, help="folder of the September OpenSim files (read only)")
    parser.add_argument("output_dir", type=Path, help="binding folder to write")
    args = parser.parse_args(argv)
    src, out = args.source_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    digest = sha256_file(src / MODEL_FILE)
    if digest != MODEL_SHA256:
        sys.exit(f"{src / MODEL_FILE}: SHA-256 {digest}, expected {MODEL_SHA256}")
    shutil.copyfile(src / MODEL_FILE, out / MODEL_FILE)

    make_markers(src / SOURCES["markers.xml"], out / "markers.xml")
    make_scaling_setup(src / SOURCES["scaling_setup.xml"], out / "scaling_setup.xml", "markers.xml")
    make_ik_setup(src / SOURCES["ik_setup.xml"], out / "ik_setup.xml")
    print(f"wrote {MODEL_FILE}, markers.xml, scaling_setup.xml, ik_setup.xml to {out}")


if __name__ == "__main__":
    main()
