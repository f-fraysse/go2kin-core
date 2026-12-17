"""OpenSim jobs for the tests, run in child processes through run_opensim_child (target "tests.pipeline.opensim_jobs:<name>").

Each is called as function(command, job_file) in the child, after the bootstrap has removed OpenSim's file
sink. The child imports this module from the repository root, so the tests put it on PYTHONPATH.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np


def load_model(command, job_file):
    """Load job["model"] and write an empty report. Does not remove the file sink itself (the test is that the
    bootstrap did)."""
    import opensim as osim

    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    osim.Model(job["model"]).initSystem()
    Path(job["result"]).write_text(json.dumps({"command": command}), encoding="utf-8")


def fail(command, job_file):
    """Say an error and stop with exit code 3, writing no report."""
    print("Error: the test job failed on purpose")
    sys.exit(3)


def sleep(command, job_file):
    """Sleep job["seconds"], then write an empty report."""
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    time.sleep(float(job["seconds"]))
    Path(job["result"]).write_text("{}", encoding="utf-8")


def pose(command, job_file):
    """Pose a model at chosen coordinates: the known answer of the ik stage's tests.

    The model is changed as the ik stage changes it (job["unclamped"], job["locked"], forces left alone: they
    do not move a pose); each pose sets the given coordinates on the default pose, then model.assemble
    satisfies the constraints (knee couplers, patellae). The coordinates read back are the truth.
    job["poses"] : list of dicts coordinate name -> value (rad or m); job["read_markers"] : marker names
    Writes coordinates.npy (N, C), rotations.npy (N, B, 3, 3), origins.npy (N, B, 3), markers.npy (N, M, 3), all
    in OpenSim ground (Y up), metres and radians; the report gives the coordinate and body names.
    """
    import opensim as osim

    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    folder = Path(job_file).parent
    model = osim.Model(job["model"])
    coordinate_set = model.updCoordinateSet()
    for name in job["unclamped"]:
        coordinate_set.get(name).set_clamped(False)
    for name, value in job["locked"].items():
        coordinate_set.get(name).setDefaultValue(float(value))
        coordinate_set.get(name).setDefaultLocked(True)
    model.initSystem()
    coordinate_set = model.getCoordinateSet()
    coordinates = [coordinate_set.get(i).getName() for i in range(coordinate_set.getSize())]
    body_set = model.getBodySet()
    bodies = [body_set.get(i).getName() for i in range(body_set.getSize())]
    marker_set = model.getMarkerSet()
    markers_read = list(job["read_markers"])

    N = len(job["poses"])
    q = np.zeros((N, len(coordinates)))
    rotations = np.zeros((N, len(bodies), 3, 3))
    origins = np.zeros((N, len(bodies), 3))
    markers = np.zeros((N, len(markers_read), 3))
    for n, values in enumerate(job["poses"]):
        state = model.initSystem()
        for name, value in values.items():
            coordinate_set.get(name).setValue(state, float(value), False)
        model.assemble(state)
        model.realizePosition(state)
        q[n] = [coordinate_set.get(c).getValue(state) for c in coordinates]
        for b, body in enumerate(bodies):
            transform = body_set.get(body).getTransformInGround(state)
            R = transform.R().asMat33()
            rotations[n, b] = [[R.get(r, c) for c in range(3)] for r in range(3)]
            p = transform.p()
            origins[n, b] = [p.get(0), p.get(1), p.get(2)]
        for m, name in enumerate(markers_read):
            p = marker_set.get(name).getLocationInGround(state)
            markers[n, m] = [p.get(0), p.get(1), p.get(2)]
    for name, array in (("coordinates", q), ("rotations", rotations), ("origins", origins), ("markers", markers)):
        np.save(folder / f"{name}.npy", array)
    Path(job["result"]).write_text(json.dumps({"coordinates": coordinates, "bodies": bodies}), encoding="utf-8")
