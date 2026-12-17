# Kinematic binding folder (`binding.json` and its OpenSim files), schema_version 0.1

## Purpose

A kinematic binding ties one keypoint set (the names a pose model outputs, e.g. HALPE_26) to one kinematic model (an OpenSim `.osim`). It says:

- where each keypoint sits on the model's bones (a marker per keypoint, fixed in one body);
- which keypoint distances scale which bodies;
- which keypoints the inverse kinematics tracks, and with which tasks.

A binding is a folder of files that only make sense together:

- the markers name the model's bodies;
- the scaling pairs and the IK tasks name the markers;
- the markers are named after the keypoints of one keypoint set.

A marker file made for another model, or an IK setup made for another marker set, can be read without error by OpenSim and still give wrong kinematics. So the core reads a binding as one unit (`load_kinematic_binding`, `find_kinematic_binding`) and checks the files against one another before it returns it (Rules, below). A broken folder is never returned.

The pose data does not name its binding. The `ik` stage chooses a binding by name (one of its parameters), and the check against pose data confirms that the binding's keypoint set and names match the pose file.

Shipped bindings live in the package, in `go2kin_core/kinematic_models/<folder>/`. `find_kinematic_binding(name)` finds one by the `name` written in its `binding.json`, not by its folder's name. A binding folder elsewhere (e.g. one written by a test) is read with `load_kinematic_binding(folder)`.

The folder does not hold:

- **No scaled model.** Scaling is per subject and per trial. The scaling step writes the scaled model into a model folder (`ik_scale.md`).
- **No weights chosen at run time.** The IK setup's weights are the defaults written out. The `ik` stage takes its weights from `pipeline/method_parameters.py`, and its run record holds the values used.
- **No run-time changes to the model.** The `.osim` is unmodified. The stage's changes (e.g. unclamping or locking coordinates) are made in memory and recorded in its run record.
- **No geometry.** No `.vtp` meshes; OpenSim warns about the missing meshes and goes on.

## Conventions

- **Names:** marker names are the keypoint names of the pose data (`left_shoulder`, not `LShoulder`), so no name table sits between the pose files and the OpenSim files.
- **Units and frames:** marker locations in metres, in the coordinate system of the marker's parent body, as OpenSim stores them.
- **File names:** every file is named in `binding.json` by a bare file name in the binding folder. No file is found by a naming convention, except `binding.json` itself.
- **Paths inside the OpenSim files:** the scaling setup names the model and marker set by the folder's own bare file names. No other file path is kept (`Unassigned`). The stage sets the marker data and output paths at run time.
- **Byte for byte:** the folder is marked `-text` in `.gitattributes`, so git never changes its line endings (the `.osim`'s SHA-256 is checked).

## Layout

The shipped binding `halpe26_rlu2023`:

```
go2kin_core/kinematic_models/
└── halpe26_rlu2023/
    ├── binding.json                    what the set is (below)
    ├── RajagopalLaiUhlrich2023.osim    the model, unmodified (byte-for-byte copy of opensim-models)
    ├── markers.xml                     the 20 keypoint locations, each in its body's coordinate system
    ├── scaling_setup.xml               the pairs and the bodies each measurement scales
    ├── ik_setup.xml                    the 20 keypoint tasks and the lumbar task
    ├── CHANGELOG.md                    every difference from the source files, with reasons
    └── LICENSE_Pose2Sim.txt            the licence of the files the three XML files derive from
```

The three XML files are made from the September 2026 files by `tools/make_halpe26_rlu2023_binding.py <SOURCE_DIR> <OUTPUT_DIR>`. Their history is in `CHANGELOG.md`.

### binding.json

```json
{
  "schema_version": "0.1",
  "kind": "go2kin.kinematic_binding",
  "name": "halpe26_rlu2023",
  "keypoint_set": "HALPE_26",
  "kinematic_model": {
    "file": "RajagopalLaiUhlrich2023.osim",
    "sha256": "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec",
    "source": "opensim-org/opensim-models, Models/Rajagopal/RajagopalLaiUhlrich2023.osim, commit d9b05d4..."
  },
  "files": {"markers": "markers.xml", "scaling_setup": "scaling_setup.xml", "ik_setup": "ik_setup.xml"},
  "ik_keypoints": ["neck", "left_shoulder", "...", "right_heel"],
  "keypoints_without_task": {
    "value": ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "head"],
    "source": "RajagopalLaiUhlrich2023 has no head body and no neck joint; ..."
  },
  "keypoint_locations_source": "Pose2Sim Markers_Halpe26.xml at commit 87f252c, ..."
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"0.1"` |
| `kind` | string | `"go2kin.kinematic_binding"` |
| `name` | string | Name of the binding; the `ik` stage's parameter names it |
| `keypoint_set` | string | Keypoint set of the pose model the binding is for: the `keypoint_set` of its model facts file |
| `kinematic_model.file` | string | File name of the `.osim` in the folder |
| `kinematic_model.sha256` | string | SHA-256 of that file, 64 lower-case hex characters |
| `kinematic_model.source` | string | Where the file comes from (repository, path, commit) |
| `files.markers` | string | File name of the marker set |
| `files.scaling_setup` | string | File name of the OpenSim scaling setup |
| `files.ik_setup` | string | File name of the OpenSim IK setup |
| `ik_keypoints` | list of strings | Keypoints with a marker and an IK task |
| `keypoints_without_task.value` | list of strings | Keypoints of the set with no marker and no task (may be empty) |
| `keypoints_without_task.source` | string | Why they have none |
| `keypoint_locations_source` | string | Where the marker locations come from, and how far they are validated |

### The OpenSim files, and what the core reads of them

The core reads the OpenSim files with Python's `xml.etree.ElementTree`, not with OpenSim, and only what the rules need. OpenSim reads the whole files when the stage runs.

| File | What it holds | What the core reads (`formats/kinematic_binding.py`) |
| --- | --- | --- |
| `.osim` | The model: bodies, joints and coordinates, constraints, forces, geometry references | `read_model_names`: the names of `Model/BodySet` bodies and of the coordinates of `Model/JointSet`, joint by joint, in file order |
| markers | A `MarkerSet`: per marker, its parent frame, its location in that frame and its `fixed` flag | `read_markers`: name, parent body (`socket_parent_frame` must be `/bodyset/<body>`), location (3 numbers, m) and `fixed`; returns `Marker` records |
| scaling setup | A `ScaleTool`: generic model and marker set, measurements (marker pairs and the bodies they scale), manual scales, marker placer | `read_scaling_setup`: per `ModelScaler` measurement, its name, its pairs and its scaled bodies (`Measurement` records), and the `MarkerPlacer` `apply` flag |
| IK setup | An `InverseKinematicsTool`: the tasks (`IKMarkerTask`, `IKCoordinateTask`) and their weights, accuracy, constraint weight | `read_ik_setup`: per marker task its name and weight (`MarkerTask`); per coordinate task its name, weight, `value_type` and `value` (`CoordinateTask`) |

Not read:

- the `apply` flags of measurements and tasks;
- the marker placer's tasks;
- the manual scales;
- time ranges;
- the subject mass;
- the model's joints, constraints, forces and geometry.

`KinematicBinding` holds all of the above, plus the absolute paths of the folder and of the four files, and the validated `binding.json` as `data`.

For a coordinate task with `value_type` `default_value`, the target is the coordinate's default value in the model (0 for `lumbar_extension`), not `value`.

A file that cannot be read, is not well-formed XML, or lacks an element the core reads raises a `ValueError` naming the file and the element. An example is `.../markers.xml: OpenSimDocument/MarkerSet/objects/Marker[left_elbow]/socket_parent_frame: missing element`.

## Rules

Each broken rule raises a `ValueError` naming the binding, the file and the entry. An example is `kinematic binding 'halpe26_rlu2023': markers.xml: marker 'left_elbow': parent body 'humerus_x' is not a body of RajagopalLaiUhlrich2023.osim`.

**`binding.json`** (`read_binding_json`, `binding_json_from_dict`):

- Every field of the table is required; unknown fields are rejected.
- `kind` is `go2kin.kinematic_binding` and `schema_version` is `0.1`.
- Every string is non-empty. `sha256` is 64 lower-case hexadecimal characters. Every file name is a bare name (no `/`, `\` or `:`), so a binding cannot point outside its folder.
- `ik_keypoints` is non-empty. No name is repeated within `ik_keypoints`, within `keypoints_without_task.value`, or across the two.

**The binding against itself** (`check_kinematic_binding`, run by `load_kinematic_binding` and `find_kinematic_binding`):

1. The `.osim` file has the SHA-256 written in `binding.json`.
2. The markers of the marker file are exactly the names of `ik_keypoints`, none repeated. Every marker's parent body is a body of the model.
3. Every pair of the scaling setup uses two different markers of the set. Every body it scales is a body of the model. Every body of the model is scaled by exactly one measurement.
4. Every marker task of the IK setup names a marker of the set, and every marker of the set has exactly one task. Every coordinate task names a coordinate of the model.

**The binding against pose data** (`check_binding_against_pose(binding, keypoint_set, keypoint_names)`). The scaling step and the `ik` stage call it with the pose model's keypoint set and the keypoint names of the pose file, in their order.

5. The binding's `keypoint_set` equals the pose model's.
6. Every name of `ik_keypoints` is a keypoint of the pose file, and every keypoint of the pose file is in `ik_keypoints` or in `keypoints_without_task`. A keypoint the binding does not know is an error. A name of `keypoints_without_task` may be absent from the pose file.

The rules do not check that a scaled model belongs to the binding. `check_ik_scale_folder` (`formats/ik_scale_formats.py`, page `ik_scale.md`) does that, from the record the scaling step writes.

## Adding a binding

For another keypoint set or another kinematic model:

1. Make a folder under `go2kin_core/kinematic_models/`, named as you like.
2. Put the model in it unmodified. Write its SHA-256 and its source in `binding.json`.
3. Write the marker file: one marker per keypoint that the model can carry, named exactly as the pose data names the keypoint, each on a body of the model. List those names in `ik_keypoints`. List every other keypoint of the set in `keypoints_without_task`, with the reason.
4. Write the scaling setup so that every body of the model is scaled by exactly one measurement, and every pair uses two of the markers. Name the model and the marker set by their bare file names, and leave every other file path `Unassigned`.
5. Write the IK setup with one marker task per marker, and coordinate tasks only for coordinates of the model. Leave every file path `Unassigned`.
6. Write `CHANGELOG.md` (sources and every change, with reasons) and the licence of any file you derived from.
7. `find_kinematic_binding("<name>")` must return it without error. Add a test for it in `tests/formats/test_kinematic_binding.py`.

## Reading it

Python, with go2kin-core:

```python
from go2kin_core.formats.kinematic_binding import find_kinematic_binding, load_kinematic_binding

from go2kin_core.formats.kinematic_binding import check_binding_against_pose
from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt

binding = find_kinematic_binding("halpe26_rlu2023")     # shipped; checked against itself
binding.model_file                                       # absolute path of the .osim
[(m.name, m.body) for m in binding.markers]              # ("neck", "torso"), ...
{m.name: m.bodies for m in binding.measurements}         # {"torso": ["torso"], "arm": [...], ...}

names = read_pose3d_filt(run / "pose3d_filt.h5").keypoint_names
check_binding_against_pose(binding, "HALPE_26", names)   # the pose model's keypoint_set (its facts file)

other = load_kinematic_binding("/abs/path/to/a/binding_folder")
```
