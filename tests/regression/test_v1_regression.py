"""Regression checks on the converted v1 trials in GO2KIN_REGRESSION_DIR (skipped when unset).

The folder is built with:
    python -m go2kin_core.adapters.v1 build-regression --v1-root <V1_ROOT> --out <REGRESSION_DIR> --cameras-json <...>
The v1 sources are found through the absolute paths stored in each adapter_record.json.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from go2kin_core.formats.calibration import read_calibration, rotation_matrix
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.subject import read_subject
from go2kin_core.formats.sync import read_sync
from go2kin_core.methods.time import offsets_in_frames

pytestmark = pytest.mark.regression

TRIALS = [Path(t["path"]).name for t in
          json.loads((Path(__file__).parent / "trials.json").read_text(encoding="utf-8"))["trials"]]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.fixture(params=TRIALS)
def trial(request, regression_dir):
    """(output folder, adapter record) of one converted trial; fails if its conversion failed."""
    name = request.param
    index = load(regression_dir / "regression_index.json")
    entry = index["trials"].get(name)
    assert entry is not None, f"{name} is not in regression_index.json"
    assert entry["status"] == "ok", f"{name} conversion failed: {entry['error']}"
    out = regression_dir / name
    return out, load(out / "adapter_record.json")


def test_every_file_passes_its_reader(trial):
    out, record = trial
    calib = read_calibration(out / "calibration.json")
    pinhole = read_calibration(out / "calibration_pinhole.json")
    sync = read_sync(out / "sync.json")
    if (out / "subject.json").exists():
        read_subject(out / "subject.json")
    else:
        assert record["subject"].startswith(("missing", "skipped"))
    assert record["kind"] == "go2kin.adapter_record"
    assert list(calib.cameras) == list(record["cameras"]) == list(pinhole.cameras) == list(sync.offsets_s)


def test_calibration_matches_v1_source(trial):
    out, record = trial
    v1 = load(record["source_calibration"])
    calib = read_calibration(out / "calibration.json")
    pinhole = read_calibration(out / "calibration_pinhole.json")
    for cid, cam in calib.cameras.items():
        v1_cam = v1["cameras"][str(record["cameras"][cid]["v1_camera_number"])]
        assert list(cam.size) == v1_cam["size"]
        assert cam.matrix.tolist() == v1_cam["matrix"]
        assert cam.distortions.tolist() == v1_cam["distortions"]
        assert cam.translation.tolist() == v1_cam["translation"]
        np.testing.assert_allclose(rotation_matrix(cam), v1_cam["rotation"], rtol=0, atol=1e-9)
        p = pinhole.cameras[cid]
        assert p.model == "pinhole" and np.all(p.distortions == 0.0)
        assert np.array_equal(p.matrix, cam.matrix)
        assert np.array_equal(p.rotation, cam.rotation)
        assert np.array_equal(p.translation, cam.translation)


def test_offsets_give_back_v1_frames(trial):
    out, record = trial
    sync = read_sync(out / "sync.json")
    if record["case"] != "new_sync":
        assert sync.method == "v1_trimmed"
        assert all(v == 0.0 for v in sync.offsets_s.values())
        return
    v1_sync = load(record["source_trial_json"])["sync"]
    expected = {cid: v1_sync["offset_frames"][str(rec["v1_camera_number"])] for cid, rec in record["cameras"].items()}
    video_fps = {cid: rec["fps"] for cid, rec in record["cameras"].items()}
    assert offsets_in_frames(sync.offsets_s, video_fps) == expected
    assert offsets_in_frames(sync.offsets_s, {cid: v1_sync["fps"] for cid in expected}) == expected


def test_video_hashes_match_record(trial):
    out, record = trial
    for cid, rec in record["cameras"].items():
        assert sha256_file(out / rec["output_video"]) == rec["sha256"], cid
