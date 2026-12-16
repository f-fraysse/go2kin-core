"""The pose3d_filt stage on a synthetic run folder holding a pose3d.h5 with known gaps and fragments.

Scene (fps 100, F = 60, P = 2, K = 3; max_gap_s 0.2 -> 20 frames):
person 0: straight lines; keypoint 0 has a gap at frames 20-21 (filled); keypoint 1 has a lone
fragment at frames 2-6 (5 samples, dropped), then a gap at frames 7-29 (23 frames, not filled);
keypoint 2 has a 0.2 m spike at frame 30, so the quality measure peaks there.
person 1: seen in frames 40-45 only (6 samples per keypoint, all dropped).
Two cameras, both used wherever a point is solved: the camera gate is off (minimum applied 2).

The camera gate has its own 4-camera scene (gate_scene, below).
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.pose3d_filt_formats import read_pose3d_filt
from go2kin_core.formats.pose3d_formats import Pose3d, read_pose3d, write_pose3d
from go2kin_core.formats.run_record import read_run_record
from go2kin_core.methods.pose3d_filt_methods import raw_minus_filtered_rms
from go2kin_core.pipeline import pose3d_filt_stage
from go2kin_core.pipeline.method_parameters import DEFAULTS, FIXED
from go2kin_core.pipeline.pose3d_filt_stage import (
    fixed_values,
    pose3d_filt_fingerprint,
    pose3d_filt_parameters,
    pose3d_filt_run,
    pose3d_filt_run_fingerprint,
)

FPS, F, P, K = 100.0, 60, 2, 3
NAMES = ["left_hip", "left_knee", "left_ankle"]
CAMERAS = ["cam01", "cam02"]


def make_pose3d(points, fps=FPS, cameras=CAMERAS, n_used=None):
    """A valid Pose3d around the given points (F, P, K, 3). Wherever a point is solved, the first n_used of the
    cameras are used and the others are available and not used; n_used int (F, P, K), default: every camera."""
    points = np.asarray(points, dtype=np.float32)
    solved = np.all(np.isfinite(points), axis=-1)                           # (F, P, K)
    n_used = np.full(solved.shape, len(cameras)) if n_used is None else np.asarray(n_used)
    c = np.arange(len(cameras))[None, None, :, None]                        # (1, 1, C, 1)
    state = np.where(c < n_used[:, :, None, :], 2, 1)                       # (F, P, C, K)
    state = np.where(solved[:, :, None, :], state, 0).astype(np.uint8)
    return Pose3d(cameras=list(cameras), keypoint_names=list(NAMES[:points.shape[2]]), fps=fps, points=points,
                  score=np.where(solved, 0.9, np.nan).astype(np.float32), camera_state=state,
                  residual=np.where(state > 0, 0.01, np.nan).astype(np.float32))


def scene_points():
    t = np.arange(F)[:, None]
    points = np.full((F, P, K, 3), np.nan)
    for k in range(K):
        points[:, 0, k] = [0.1 * k, 0.5, 1.0] + t * [0.01, 0.002, -0.003]
    points[20:22, 0, 0] = np.nan                                            # filled
    points[:2, 0, 1] = np.nan
    points[7:30, 0, 1] = np.nan                                             # 2-6 alone: dropped
    points[30, 0, 2] += [0.2, 0.0, 0.0]                                     # a spike
    for k in range(K):
        points[40:46, 1, k] = [2.0, 0.1 * k, 1.0]                          # 6 samples: dropped
    return points


def write_run(folder, points=None, fps=FPS, cameras=CAMERAS, n_used=None):
    folder.mkdir(parents=True, exist_ok=True)
    write_pose3d(folder / "pose3d.h5", make_pose3d(scene_points() if points is None else points, fps, cameras, n_used))


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / "run"
    write_run(folder)
    return folder


def run_filt(folder, config=None):
    return pose3d_filt_run({}, folder, config, "cpu", None, None, None, None)


def fingerprint_of(folder, config=None):
    return pose3d_filt_run_fingerprint({}, folder, config)


# --- config ---------------------------------------------------------------------------------------

def test_pose3d_filt_parameters_defaults_and_user_values():
    p = pose3d_filt_parameters({"cutoff_hz": 6})
    assert p["cutoff_hz"] == {"value": 6, "source": "user"}
    assert p["max_gap_s"] == {"value": 0.2, "source": "default"}
    assert p["min_cameras_to_keep"] == {"value": 3, "source": "default"}
    assert set(p) == set(DEFAULTS["pose3d_filt"]) == {"cutoff_hz", "max_gap_s", "min_cameras_to_keep"}
    assert pose3d_filt_parameters(None) == pose3d_filt_parameters({})
    assert pose3d_filt_parameters({"max_gap_s": 0})["max_gap_s"]["value"] == 0          # 0 fills nothing
    assert pose3d_filt_parameters({"min_cameras_to_keep": 2})["min_cameras_to_keep"] == {"value": 2, "source": "user"}
    assert DEFAULTS["pose3d_filt"] == {"cutoff_hz": 12.0, "max_gap_s": 0.2, "min_cameras_to_keep": 3}
    assert {name: f["value"] for name, f in FIXED["pose3d_filt"].items()} == {"filter_order": 2,
                                                                              "min_fragment_samples": 10}


@pytest.mark.parametrize("config, match", [
    ({"filter_order": 4}, "unknown keys"),
    ({"cutoff_hz": 0}, "cutoff_hz"),
    ({"cutoff_hz": -1.0}, "cutoff_hz"),
    ({"cutoff_hz": float("nan")}, "cutoff_hz"),
    ({"cutoff_hz": float("inf")}, "cutoff_hz"),
    ({"cutoff_hz": True}, "cutoff_hz"),
    ({"cutoff_hz": "12"}, "cutoff_hz"),
    ({"max_gap_s": -0.01}, "max_gap_s"),
    ({"max_gap_s": float("inf")}, "max_gap_s"),
    ({"max_gap_s": False}, "max_gap_s"),
    ({"max_gap_s": "0.2"}, "max_gap_s"),
    ({"min_cameras_to_keep": 1}, "min_cameras_to_keep must be an integer of at least 2, got 1"),
    ({"min_cameras_to_keep": 3.0}, "min_cameras_to_keep"),
    ({"min_cameras_to_keep": True}, "min_cameras_to_keep"),
    ({"min_cameras_to_keep": "3"}, "min_cameras_to_keep"),
])
def test_pose3d_filt_parameters_rejected(config, match):
    with pytest.raises(ValueError, match=match):
        pose3d_filt_parameters(config)


def test_min_fragment_samples_is_the_shortest_fragment_filtfilt_accepts_with_filter_order():
    """The two fixed values stay in step: changing filter_order without min_fragment_samples fails here."""
    from scipy import signal

    order = FIXED["pose3d_filt"]["filter_order"]["value"]
    shortest = FIXED["pose3d_filt"]["min_fragment_samples"]["value"]
    b, a = signal.butter(order, DEFAULTS["pose3d_filt"]["cutoff_hz"] / (FPS / 2))
    with pytest.raises(ValueError):
        signal.filtfilt(b, a, np.zeros((shortest - 1, 3)), axis=0)
    signal.filtfilt(b, a, np.zeros((shortest, 3)), axis=0)


# --- the stage on the synthetic scene -------------------------------------------------------------

def test_the_record_and_the_file(run):
    record = run_filt(run)
    assert record.status == "completed" and record.stage == "pose3d_filt" and record.run_id == "run"
    assert record.spec_version == "0.2"
    filt = read_pose3d_filt(run / "pose3d_filt.h5")
    pose3d = read_pose3d(run / "pose3d.h5")
    assert filt.keypoint_names == pose3d.keypoint_names and filt.fps == FPS
    assert filt.points.shape == (F, P, K, 3) and filt.state.shape == (F, P, K)

    # The file against pose3d.h5: measured only where pose3d.h5 has a point, interpolated only where it has none.
    raw_has = np.all(np.isfinite(pose3d.points), axis=-1)
    assert np.all(raw_has[filt.state == 1]) and not np.any(raw_has[filt.state == 2])
    np.testing.assert_array_equal(np.argwhere(filt.state == 2), [[20, 0, 0], [21, 0, 0]])
    assert np.all(filt.state[:30, 0, 1] == 0) and np.all(filt.state[30:, 0, 1] == 1)
    assert np.all(filt.state[:, 1] == 0)

    qa = record.qa
    assert (qa["n_frames"], qa["fps"], qa["n_persons"], qa["n_keypoints"], qa["max_gap_frames"]) == (F, FPS, P, K, 20)
    assert (qa["n_cameras"], qa["min_cameras_to_keep_applied"]) == (2, 2)     # a 2-camera scene: the gate is off
    assert list(qa) == ["n_frames", "fps", "n_persons", "n_keypoints", "n_cameras", "min_cameras_to_keep_applied",
                        "max_gap_frames", "persons"]
    p0, p1 = qa["persons"]
    assert p0["samples"] == {"masked_below_min_cameras": 0, "measured": F * K - 2 - 30, "interpolated": 2,
                             "dropped_in_short_fragments": 5}
    assert p0["fragments_dropped"] == 1
    rms = raw_minus_filtered_rms(pose3d.points.astype(np.float64), filt.points.astype(np.float64), filt.state)
    values = rms[np.isfinite(rms[:, 0]), 0]
    assert p0["raw_minus_filtered_rms_m"] == {"median": float(np.median(values)),
                                              "p95": float(np.percentile(values, 95)),
                                              "max": float(values.max()), "max_frame": 30}
    assert p1 == {"samples": {"masked_below_min_cameras": 0, "measured": 0, "interpolated": 0,
                              "dropped_in_short_fragments": 6 * K},
                  "fragments_dropped": K, "raw_minus_filtered_rms_m": None}           # no sample left: null

    assert record.inputs == {"pose3d": {"file": "pose3d.h5", "sha256": sha256_file(run / "pose3d.h5")}}
    assert record.outputs == {"pose3d_filt": {"file": "pose3d_filt.h5", "sha256": sha256_file(run / "pose3d_filt.h5")}}
    assert record.parameters == {"cutoff_hz": {"value": 12.0, "source": "default"},
                                 "max_gap_s": {"value": 0.2, "source": "default"},
                                 "min_cameras_to_keep": {"value": 3, "source": "default"}}
    assert record.fixed == FIXED["pose3d_filt"]
    assert record.models == {} and record.execution == {} and record.warnings == []
    assert set(record.software) == {"go2kin_core", "git_commit", "git_dirty", "python", "numpy", "h5py", "scipy"}
    assert read_run_record(run / "records" / "pose3d_filt.json") == record


def test_max_frame_is_the_first_frame_of_a_tie(tmp_path):
    points = np.full((F, 1, 1, 3), np.nan)
    points[:, 0, 0] = 0.0
    points[[20, 40], 0, 0] = [0.1, 0.0, 0.0]                                 # the same spike twice
    write_run(tmp_path / "run", points)
    measure = run_filt(tmp_path / "run").qa["persons"][0]["raw_minus_filtered_rms_m"]
    assert measure["max_frame"] == 20


def test_max_gap_s_from_the_config_is_honoured(run):
    record = run_filt(run, {"max_gap_s": 0.01})                             # 1 frame: the 2-frame gap stays
    assert record.qa["max_gap_frames"] == 1
    assert record.qa["persons"][0]["samples"]["interpolated"] == 0
    assert np.all(read_pose3d_filt(run / "pose3d_filt.h5").state[20:22, 0, 0] == 0)


def test_no_person_gives_an_empty_person_axis(tmp_path):
    write_run(tmp_path / "run", np.zeros((F, 0, K, 3)))
    record = run_filt(tmp_path / "run")
    filt = read_pose3d_filt(tmp_path / "run" / "pose3d_filt.h5")
    assert filt.points.shape == (F, 0, K, 3) and filt.state.shape == (F, 0, K)
    assert record.qa["n_persons"] == 0 and record.qa["persons"] == []


# --- the camera gate ------------------------------------------------------------------------------

FOUR_CAMERAS = ["cam01", "cam02", "cam03", "cam04"]


def gate_scene():
    """4 cameras, one person, F = 60, K = 3, straight lines; cameras used per point (minimum applied 3):
    keypoint 0: 3 cameras, but 2 in frames 40-44 (5 masked, a gap of 5: filled, state 2);
    keypoint 1: 4 cameras, but 2 in frames 10-54 (45 masked, not filled); frames 55-59 are left alone
                (5 samples: dropped in a short fragment);
    keypoint 2: missing in frames 0-4, 3 cameras elsewhere (nothing masked).
    Per person: solved 175 = masked 50 + measured 120 + dropped 5; interpolated 5."""
    t = np.arange(F)[:, None]
    points = np.stack([[0.1 * k, 0.5, 1.0] + t * [0.01, 0.002, -0.003] for k in range(3)], axis=1)[:, None]
    n_used = np.zeros((F, 1, 3), dtype=int)
    n_used[:, 0, 0] = 3
    n_used[40:45, 0, 0] = 2
    n_used[:, 0, 1] = 4
    n_used[10:55, 0, 1] = 2
    n_used[5:, 0, 2] = 3
    points[:5, 0, 2] = np.nan
    return points, n_used


def test_the_gate_masks_points_with_fewer_cameras_than_the_minimum_applied(tmp_path):
    points, n_used = gate_scene()
    write_run(tmp_path / "run", points, cameras=FOUR_CAMERAS, n_used=n_used)
    record = run_filt(tmp_path / "run")
    qa = record.qa
    assert (qa["n_cameras"], qa["min_cameras_to_keep_applied"]) == (4, 3)
    (person,) = qa["persons"]
    assert person["samples"] == {"masked_below_min_cameras": 50, "measured": 120, "interpolated": 5,
                                 "dropped_in_short_fragments": 5}
    assert person["fragments_dropped"] == 1
    state = read_pose3d_filt(tmp_path / "run" / "pose3d_filt.h5").state[:, 0]          # (F, K)
    np.testing.assert_array_equal(np.flatnonzero(state[:, 0] == 2), range(40, 45))
    assert np.all(state[:10, 1] == 1) and np.all(state[10:, 1] == 0)
    assert np.all(state[:5, 2] == 0) and np.all(state[5:, 2] == 1)
    assert np.all(n_used[:, 0][state == 1] >= 3)                                       # none kept below the minimum


def test_the_identity_solved_equals_masked_plus_measured_plus_dropped(tmp_path):
    """Per person, from the two files: every solved point of pose3d.h5 is masked, measured or dropped."""
    rng = np.random.default_rng(3)
    points = np.cumsum(rng.normal(scale=0.01, size=(F, P, K, 3)), axis=0)
    missing = rng.random((F, P, K)) < 0.2
    points[missing] = np.nan
    n_used = np.where(missing, 0, rng.integers(2, 5, size=(F, P, K)))
    write_run(tmp_path / "run", points, cameras=FOUR_CAMERAS, n_used=n_used)
    record = run_filt(tmp_path / "run")
    pose3d = read_pose3d(tmp_path / "run" / "pose3d.h5")
    filt = read_pose3d_filt(tmp_path / "run" / "pose3d_filt.h5")
    solved = np.all(np.isfinite(pose3d.points), axis=-1)                                 # (F, P, K)
    used = np.sum(pose3d.camera_state == 2, axis=2)                                      # (F, P, K)
    masked = solved & (used < 3)
    assert masked.any()
    for p, person in enumerate(record.qa["persons"]):
        s = person["samples"]
        assert s["masked_below_min_cameras"] == int(masked[:, p].sum())
        assert s["measured"] == int(np.sum(filt.state[:, p] == 1))
        assert s["dropped_in_short_fragments"] == int(np.sum(solved[:, p] & ~masked[:, p] & (filt.state[:, p] == 0)))
        assert (s["masked_below_min_cameras"] + s["measured"] + s["dropped_in_short_fragments"]
                == int(solved[:, p].sum()))


def test_min_cameras_to_keep_from_the_config_is_honoured(tmp_path):
    points, n_used = gate_scene()
    write_run(tmp_path / "run", points, cameras=FOUR_CAMERAS, n_used=n_used)
    record = run_filt(tmp_path / "run", {"min_cameras_to_keep": 2})                     # the gate is off
    assert record.parameters["min_cameras_to_keep"] == {"value": 2, "source": "user"}
    assert record.qa["min_cameras_to_keep_applied"] == 2
    assert record.qa["persons"][0]["samples"] == {"masked_below_min_cameras": 0, "measured": 175,
                                                  "interpolated": 0, "dropped_in_short_fragments": 0}


def test_a_2_camera_input_masks_nothing_and_records_a_minimum_applied_of_2(tmp_path):
    write_run(tmp_path / "gate4")
    write_run(tmp_path / "gate2")
    record = run_filt(tmp_path / "gate4", {"min_cameras_to_keep": 4})
    assert (record.qa["n_cameras"], record.qa["min_cameras_to_keep_applied"]) == (2, 2)
    assert all(person["samples"]["masked_below_min_cameras"] == 0 for person in record.qa["persons"])
    run_filt(tmp_path / "gate2", {"min_cameras_to_keep": 2})
    a, b = (read_pose3d_filt(tmp_path / name / "pose3d_filt.h5") for name in ("gate4", "gate2"))
    np.testing.assert_array_equal(a.points, b.points)
    np.testing.assert_array_equal(a.state, b.state)


# --- refusals and failures ------------------------------------------------------------------------

def _assert_failed(folder, config, match, fingerprint_computed):
    with pytest.raises(ValueError, match=match):
        run_filt(folder, config)
    assert not (folder / "pose3d_filt.h5").exists()
    record = read_run_record(folder / "records" / "pose3d_filt.json")
    assert record.status == "failed" and record.outputs == {}
    assert (record.fingerprint is not None) == fingerprint_computed
    assert len(record.warnings) == 1 and record.warnings[0].startswith("ValueError: ")
    return record


@pytest.mark.parametrize("cutoff_hz", [50.0, 60])
def test_a_cutoff_at_or_above_half_the_frame_rate_is_refused(run, cutoff_hz):
    record = _assert_failed(run, {"cutoff_hz": cutoff_hz},
                            rf"cutoff_hz {cutoff_hz} Hz is at or above half the frame rate of .*pose3d\.h5 "
                            r"\(fps 100\.0, fps / 2 = 50\.0 Hz\)", fingerprint_computed=True)
    assert set(record.inputs) == {"pose3d"} and record.qa == {}


def test_a_cutoff_just_below_half_the_frame_rate_runs(tmp_path):
    write_run(tmp_path / "run", fps=25.0)
    assert run_filt(tmp_path / "run", {"cutoff_hz": 12.0}).status == "completed"


def test_missing_pose3d_is_refused(tmp_path):
    (tmp_path / "run").mkdir()
    _assert_failed(tmp_path / "run", None, r"pose3d_filt: .*pose3d\.h5 not found", fingerprint_computed=False)
    with pytest.raises(ValueError, match="not found"):
        fingerprint_of(tmp_path / "run")


def test_failure_after_writing_leaves_no_pose3d_filt_h5_and_a_failed_record(run, monkeypatch):
    def hashing_fails_on_the_output(path):
        if Path(path).name == "pose3d_filt.h5":
            assert Path(path).is_file()                    # the output was written before this failure
            raise OSError("hashing failed")
        return sha256_file(path)

    monkeypatch.setattr(pose3d_filt_stage, "sha256_file", hashing_fails_on_the_output)
    with pytest.raises(OSError, match="hashing failed"):
        run_filt(run)
    assert not (run / "pose3d_filt.h5").exists()
    record = read_run_record(run / "records" / "pose3d_filt.json")
    assert record.status == "failed" and record.outputs == {} and record.warnings == ["OSError: hashing failed"]
    assert record.fingerprint is not None and set(record.inputs) == {"pose3d"}


@pytest.mark.parametrize("existing", ["pose3d_filt.h5", "records/pose3d_filt.json"])
def test_pose3d_filt_run_refuses_its_own_existing_files(run, existing):
    (run / "records").mkdir(exist_ok=True)
    (run / existing).write_bytes(b"earlier")
    with pytest.raises(ValueError, match="already exists; not overwriting"):
        run_filt(run)
    assert (run / existing).read_bytes() == b"earlier"


def test_relative_output_dir_is_refused():
    with pytest.raises(ValueError, match="must be absolute"):
        run_filt(Path("run"))


def test_pose3d_filt_run_public_signatures():
    run_parameters = inspect.signature(pose3d_filt_stage.pose3d_filt_run).parameters
    assert list(run_parameters) == ["videos", "output_dir", "config", "device", "workers", "video_hashes",
                                    "calibration", "sync"]
    assert run_parameters["device"].default == "cuda" and run_parameters["workers"].default is None
    assert list(inspect.signature(pose3d_filt_stage.pose3d_filt_run_fingerprint).parameters) == [
        "videos", "output_dir", "config", "video_hashes", "calibration", "sync"]


# --- the fingerprint ------------------------------------------------------------------------------

def test_pose3d_filt_run_fingerprint_equals_the_recorded_one_and_follows_its_inputs(run, tmp_path, monkeypatch):
    config = {"cutoff_hz": 8.0}
    record = run_filt(run, config)
    assert fingerprint_of(run, config) == record.fingerprint
    assert pose3d_filt_run_fingerprint({"cam01": "x.mp4"}, run, config, {"cam01": "f" * 64}, tmp_path / "c.json",
                                       tmp_path / "s.json") == record.fingerprint       # unused arguments
    assert fingerprint_of(run) != record.fingerprint                                     # a parameter
    assert fingerprint_of(run, {"cutoff_hz": 8.0, "max_gap_s": 0.2}) == record.fingerprint
    assert fingerprint_of(run, {"cutoff_hz": 8.0, "max_gap_s": 0.1}) != record.fingerprint
    assert fingerprint_of(run, {"cutoff_hz": 8.0, "min_cameras_to_keep": 3}) == record.fingerprint
    assert fingerprint_of(run, {"cutoff_hz": 8.0, "min_cameras_to_keep": 2}) != record.fingerprint
    with monkeypatch.context() as m:
        m.setitem(FIXED["pose3d_filt"]["filter_order"], "value", 4)                       # a fixed value
        assert fingerprint_of(run, config) != record.fingerprint
    assert fingerprint_of(run, config) == record.fingerprint
    points = scene_points()
    points[50, 0, 0, 0] += 0.001                                                         # pose3d.h5 changed
    write_run(run, points)
    assert fingerprint_of(run, config) != record.fingerprint
    write_run(run)                                                                       # same content again
    assert fingerprint_of(run, config) == record.fingerprint


LIBRARIES = {"scipy": "1.14.1", "numpy": "2.4.6", "opencv": "4.11.0"}
INPUT_HASHES = {"pose3d": "e" * 64}


def test_pose3d_filt_fingerprint_ignores_sources_and_recorded_only_libraries():
    p, fixed = pose3d_filt_parameters({}), fixed_values()
    base = pose3d_filt_fingerprint(INPUT_HASHES, p, fixed, LIBRARIES)
    user = {k: dict(v, source="user") for k, v in p.items()}
    elsewhere = {k: dict(v, source="elsewhere") for k, v in fixed.items()}
    assert pose3d_filt_fingerprint(INPUT_HASHES, user, elsewhere, dict(LIBRARIES, numpy="1.0", opencv="1.0")) == base
    assert pose3d_filt_fingerprint(INPUT_HASHES, p, fixed, dict(LIBRARIES, scipy="1.15.0")) != base


def test_pose3d_filt_fingerprint_value_pinned():
    # Value recomputed on 2026-12-17 (session 7c): the camera gate, SPEC_VERSION 0.2 and the parameter
    # min_cameras_to_keep. Before: sha256:d0b10f6906680c25a80c9eed8f31de477af9d853f68bdb493869a812f058d4f8 (session 7b
    # code, SPEC_VERSION 0.1). Moving defaults or fixed values between files must not change it.
    p, fixed = pose3d_filt_parameters({}), fixed_values()
    assert pose3d_filt_fingerprint(INPUT_HASHES, p, fixed, LIBRARIES) == (
        "sha256:d6f4233a92fa14f11bc09c2b9bcb04c82934e4e4e5c7a61f3e2007bcf93d525b")
