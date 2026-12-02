"""v1 adapter on synthetic v1 trials built in tmp_path (tiny PyAV videos, fake JSON)."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from go2kin_core.adapters.v1 import (
    LEGACY_NOTE,
    PINHOLE_NOTE,
    V1ConversionError,
    build_regression,
    convert_v1_trial,
    main,
)
from go2kin_core.formats.calibration import read_calibration, rotation_matrix
from go2kin_core.formats.hashing import sha256_file
from go2kin_core.formats.subject import read_subject
from go2kin_core.formats.sync import read_sync
from go2kin_core.methods.time import offsets_in_frames
from tests.conftest import write_tiny_video

W, H = 64, 48
SERIALS = {1: "C3501326042700", 2: "C3501326054100", 3: "C3501326054460", 4: "C3501326062418"}


def v1_calibration(cal_cams=(1, 2, 3, 4), size=(W, H), led_roi=True, fisheye=False):
    rng = np.random.default_rng(42)
    cameras = {}
    for n in cal_cams:
        c = {
            "size": list(size),
            "rotation_count": 0,
            "error": 0.25 + 0.01 * n,
            "fisheye": fisheye,
            "ignore": False,
            "matrix": [[50.0 + n, 0.0, 32.0], [0.0, 50.5 + n, 24.0], [0.0, 0.0, 1.0]],
            "distortions": [0.05, -0.2, -0.006, 0.001, 0.22],
            "rotation": Rotation.from_rotvec(rng.uniform(-2, 2, size=3)).as_matrix().tolist(),
            "translation": rng.uniform(-3, 3, size=3).tolist(),
            "grid_count": 30,
        }
        if led_roi:
            c["led_roi"] = [10 * n, 20, 8, 8]
        cameras[str(n)] = c
    return {
        "charuco": {"columns": 5, "rows": 7, "board_height": 59.4, "board_width": 84.1,
                    "dictionary": "DICT_4X4_50", "aruco_scale": 0.75, "inverted": False,
                    "square_size_overide_cm": 11.9},
        "cameras": cameras,
    }


def make_v1_trial(root, case="new_sync", cams=(1, 2, 3, 4), cal_cams=(1, 2, 3, 4), frames=None, fps=100,
                  video_size=(W, H), subject=True, sync_method="light", offsets=None, reference=2,
                  trial_name="T01"):
    """Build <root>/proj/sessions/S1/<trial_name>/ in one of the v1 layouts; return (trial_dir, v1 calibration)."""
    project = root / "proj"
    trial_dir = project / "sessions" / "S1" / trial_name
    trial_dir.mkdir(parents=True)
    (project / "calibrations").mkdir()
    cal = v1_calibration(cal_cams)
    (project / "calibrations" / "cal_A.json").write_text(json.dumps(cal), encoding="utf-8")
    if subject:
        (project / "subjects").mkdir()
        (project / "subjects" / "P9.json").write_text(json.dumps(
            {"subject_id": "P9", "initials": "AB", "age": 30, "sex": "F", "height_m": 1.7, "mass_kg": 60.0,
             "notes": ""}), encoding="utf-8")

    trial = {"trial_name": trial_name, "session_name": "S1", "subject_id": "P9", "calibration_file": "cal_A",
             "date": "2026-11-02", "time": "15:36:03", "cameras_used": [SERIALS[n] for n in cams],
             "synced": True, "processed": True}
    frames = frames or {n: 6 for n in cams}
    if case == "new_sync":
        offsets = offsets or {1: 2, 2: 0, 3: 3, 4: 4}
        trial["sync_method"] = sync_method
        trial["sync"] = {"fps": 100.0, "reference_cam": reference,
                         "offset_frames": {str(n): offsets[n] for n in cams}}
        video_dir = trial_dir / "processed" / "videos"
    elif case in ("legacy", "legacy_with_sync_method"):
        if case == "legacy_with_sync_method":
            trial["sync_method"] = "light"
        video_dir = trial_dir / "video" / "synced"
        for n in cams:  # raw videos stay in video/ (longer than the trimmed ones)
            write_tiny_video(trial_dir / "video" / f"{trial_name}_GP{n}.MP4", n_frames=frames[n] + 3,
                             width=video_size[0], height=video_size[1], fps=fps)
        (video_dir / "sync_onsets.png").parent.mkdir(parents=True, exist_ok=True)
        (video_dir / "sync_onsets.png").write_bytes(b"png")
    elif case == "unknown":
        video_dir = trial_dir / "video"  # raw videos only: neither offsets nor a synced folder
    else:
        raise ValueError(case)
    for n in cams:
        write_tiny_video(video_dir / f"{trial_name}_GP{n}.MP4", n_frames=frames[n],
                         width=video_size[0], height=video_size[1], fps=fps)
    if case != "unknown":
        write_tiny_video(video_dir / "stitched_videos.mp4", n_frames=2, width=W, height=H, fps=fps)
    (trial_dir / "trial.json").write_text(json.dumps(trial), encoding="utf-8")
    return trial_dir, cal


@pytest.fixture
def cameras_json(tmp_path):
    path = tmp_path / "cameras.json"
    path.write_text(json.dumps({"cameras": {str(n): {"serial": s, "lens": "Linear", "resolution": "1080", "fps": 30}
                                            for n, s in SERIALS.items()}}), encoding="utf-8")
    return path


def test_new_sync(tmp_path, cameras_json):
    trial_dir, cal = make_v1_trial(tmp_path, "new_sync", frames={1: 8, 2: 6, 3: 9, 4: 10})
    out = tmp_path / "out"
    record = convert_v1_trial(trial_dir, out, cameras_json=cameras_json)
    assert record["case"] == "new_sync"
    assert sorted(p.name for p in out.iterdir()) == [
        "adapter_record.json", "calibration.json", "calibration_pinhole.json", "subject.json", "sync.json", "videos"]
    assert sorted(p.name for p in (out / "videos").iterdir()) == [f"T01_cam0{n}.mp4" for n in (1, 2, 3, 4)]

    sync = read_sync(out / "sync.json")
    assert (sync.status, sync.method, sync.reference_camera) == ("synced", "light", "cam02")
    assert sync.offsets_s == {"cam01": 0.02, "cam02": 0.0, "cam03": 0.03, "cam04": 0.04}
    fps = {cid: rec["fps"] for cid, rec in record["cameras"].items()}
    assert offsets_in_frames(sync.offsets_s, fps) == {"cam01": 2, "cam02": 0, "cam03": 3, "cam04": 4}
    assert sync.method_params == {"led_roi_px": {f"cam0{n}": [10 * n, 20, 8, 8] for n in (1, 2, 3, 4)}}
    assert sync.provenance["source_offsets_frames"] == {"cam01": 2, "cam02": 0, "cam03": 3, "cam04": 4}
    assert sync.provenance["estimated_by"] == "go2kin v1 light_sync"

    calib = read_calibration(out / "calibration.json")
    assert list(calib.cameras) == ["cam01", "cam02", "cam03", "cam04"]
    for n in (1, 2, 3, 4):
        cam, v1 = calib.cameras[f"cam0{n}"], cal["cameras"][str(n)]
        assert cam.model == "brown_conrady"
        assert cam.estimated_coefficients == ["k1", "k2", "p1", "p2", "k3"]
        assert cam.matrix.tolist() == v1["matrix"]
        assert cam.distortions.tolist() == v1["distortions"]
        assert cam.translation.tolist() == v1["translation"]
        np.testing.assert_allclose(rotation_matrix(cam), v1["rotation"], rtol=0, atol=1e-12)
        assert cam.quality == {"intrinsic_rms_px": v1["error"], "intrinsic_frames": 30}
        assert cam.metadata == {"serial": SERIALS[n], "lens_mode": "linear", "zoom": None, "intrinsics_source": None}
    assert calib.board == {"type": "charuco", "columns": 5, "rows": 7, "square_size_m": 0.119,
                           "marker_ratio": 0.75, "dictionary": "DICT_4X4_50"}
    assert calib.extrinsics_quality == {"bundle_rms_px": None, "n_points": None}
    assert calib.provenance["source_file"] == "calibrations/cal_A.json"
    assert calib.provenance["dropped_cameras"] == []
    assert calib.provenance["v1_charuco"] == cal["charuco"]

    pinhole = read_calibration(out / "calibration_pinhole.json")
    for cid, cam in pinhole.cameras.items():
        assert cam.model == "pinhole" and cam.estimated_coefficients == []
        assert np.all(cam.distortions == 0.0)
        assert np.array_equal(cam.matrix, calib.cameras[cid].matrix)
        assert np.array_equal(cam.rotation, calib.cameras[cid].rotation)
    assert pinhole.provenance["derived"] == PINHOLE_NOTE

    subject = read_subject(out / "subject.json")
    assert (subject.subject_id, subject.height_m, subject.mass_kg) == ("P9", 1.7, 60.0)

    on_disk = json.loads((out / "adapter_record.json").read_text(encoding="utf-8"))
    assert on_disk == record
    assert record["warnings"] == []
    assert all(c["passed"] for c in record["checks"])
    assert {c["name"] for c in record["checks"]} >= {"resolution_matches_calibration", "fps_matches_sync_fps"}
    for cid, rec in record["cameras"].items():
        assert rec["sha256"] == sha256_file(out / rec["output_video"])
        assert rec["frame_count_exact"] is None  # not computed for offset trials
    assert record["cameras"]["cam04"]["frame_count_header"] == 10
    for name, digest in record["files_written"].items():
        assert sha256_file(out / name) == digest


def test_new_sync_audio_has_no_method_params(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync", sync_method="audio")
    convert_v1_trial(trial_dir, tmp_path / "out")
    sync = read_sync(tmp_path / "out" / "sync.json")
    assert sync.method == "audio" and sync.method_params is None


def test_new_sync_unknown_method_fails(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync", sync_method="clap")
    with pytest.raises(V1ConversionError, match="sync_method"):
        convert_v1_trial(trial_dir, tmp_path / "out")


def test_new_sync_fps_mismatch_fails(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync", fps=30)
    with pytest.raises(V1ConversionError, match="fps_matches_sync_fps"):
        convert_v1_trial(trial_dir, tmp_path / "out")


def test_legacy_trimmed(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "legacy", fps=30)
    record = convert_v1_trial(trial_dir, tmp_path / "out")
    assert record["case"] == "legacy_trimmed"
    assert record["source_video_dir"].endswith("synced")
    sync = read_sync(tmp_path / "out" / "sync.json")
    assert (sync.status, sync.method, sync.reference_camera) == ("synced", "v1_trimmed", "cam01")
    assert sync.offsets_s == {f"cam0{n}": 0.0 for n in (1, 2, 3, 4)}
    assert sync.provenance == {"converted_from": "go2kin_v1", "note": LEGACY_NOTE}
    assert all(rec["frame_count_exact"] == 6 for rec in record["cameras"].values())
    assert any(c["name"] == "trimmed_frame_counts_equal" and c["passed"] for c in record["checks"])


def test_legacy_with_sync_method_is_trimmed(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "legacy_with_sync_method", fps=30)
    record = convert_v1_trial(trial_dir, tmp_path / "out")
    assert record["case"] == "legacy_trimmed"
    sync = read_sync(tmp_path / "out" / "sync.json")
    assert sync.method == "v1_trimmed"
    assert sync.provenance["v1_sync_method"] == "light"


def test_legacy_unequal_frame_counts_fails(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "legacy", fps=30, frames={1: 6, 2: 6, 3: 7, 4: 6})
    out = tmp_path / "out"
    with pytest.raises(V1ConversionError, match="trimmed_frame_counts_equal"):
        convert_v1_trial(trial_dir, out)
    assert not out.exists()  # nothing written


def test_resolution_mismatch_fails(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync", video_size=(W, H + 16))
    with pytest.raises(V1ConversionError, match="resolution_matches_calibration"):
        convert_v1_trial(trial_dir, tmp_path / "out")


def test_unknown_layout_fails(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "unknown", fps=30)
    with pytest.raises(V1ConversionError, match="unknown v1 layout"):
        convert_v1_trial(trial_dir, tmp_path / "out")


def test_two_cameras_keep_v1_numbers(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "legacy", cams=(1, 3), fps=30)
    record = convert_v1_trial(trial_dir, tmp_path / "out")
    assert list(record["cameras"]) == ["cam01", "cam03"]
    calib = read_calibration(tmp_path / "out" / "calibration.json")
    assert list(calib.cameras) == ["cam01", "cam03"]
    assert calib.provenance["dropped_cameras"] == ["cam02", "cam04"]
    assert list(read_sync(tmp_path / "out" / "sync.json").offsets_s) == ["cam01", "cam03"]
    assert sorted(p.name for p in (tmp_path / "out" / "videos").iterdir()) == ["T01_cam01.mp4", "T01_cam03.mp4"]


def test_camera_missing_from_calibration_fails(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "legacy", cal_cams=(1, 2, 3), fps=30)
    with pytest.raises(V1ConversionError, match="camera_in_calibration"):
        convert_v1_trial(trial_dir, tmp_path / "out")


def test_camera_missing_offset_fails(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync")
    trial = json.loads((trial_dir / "trial.json").read_text())
    del trial["sync"]["offset_frames"]["3"]
    (trial_dir / "trial.json").write_text(json.dumps(trial))
    with pytest.raises(V1ConversionError, match="camera_has_offset"):
        convert_v1_trial(trial_dir, tmp_path / "out")


def test_missing_subject_is_a_warning(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync", subject=False)
    record = convert_v1_trial(trial_dir, tmp_path / "out")
    assert not (tmp_path / "out" / "subject.json").exists()
    assert record["subject"].startswith("missing")
    assert any("subject" in w for w in record["warnings"])


def test_no_subject_flag_skips_quietly(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync")
    record = convert_v1_trial(trial_dir, tmp_path / "out", subject=False)
    assert not (tmp_path / "out" / "subject.json").exists()
    assert record["subject"] == "skipped (--no-subject)"
    assert record["warnings"] == []


def test_refuses_non_empty_out_dir(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync")
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(V1ConversionError, match="not empty"):
        convert_v1_trial(trial_dir, out)
    convert_v1_trial(trial_dir, out, overwrite=True)
    assert (out / "keep.txt").exists()  # overwrite replaces only the adapter's own files
    assert (out / "calibration.json").exists()


def test_refuses_out_dir_inside_trial(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync")
    with pytest.raises(V1ConversionError, match="read only"):
        convert_v1_trial(trial_dir, trial_dir / "converted")


def test_v1_trial_is_not_modified(tmp_path):
    trial_dir, _ = make_v1_trial(tmp_path, "legacy", fps=30)
    before = {p: sha256_file(p) for p in (tmp_path / "proj").rglob("*") if p.is_file()}
    convert_v1_trial(trial_dir, tmp_path / "out")
    after = {p: sha256_file(p) for p in (tmp_path / "proj").rglob("*") if p.is_file()}
    assert before == after


def test_cli_convert(tmp_path, cameras_json, capsys):
    trial_dir, _ = make_v1_trial(tmp_path, "new_sync")
    out = tmp_path / "out"
    assert main(["convert", "--trial", str(trial_dir), "--out", str(out), "--cameras-json", str(cameras_json),
                 "--no-subject"]) == 0
    assert (out / "sync.json").exists() and not (out / "subject.json").exists()
    assert main(["convert", "--trial", str(trial_dir), "--out", str(out)]) == 1
    assert "not empty" in capsys.readouterr().err


def test_build_regression_continues_after_failure(tmp_path, cameras_json):
    v1_root = tmp_path / "v1"
    good, _ = make_v1_trial(v1_root / "a", "new_sync", trial_name="good")
    bad, _ = make_v1_trial(v1_root / "b", "unknown", fps=30, trial_name="bad")
    trials = tmp_path / "trials.json"
    trials.write_text(json.dumps({"trials": [
        {"path": bad.relative_to(v1_root).as_posix(), "case": "broken", "notes": "n1"},
        {"path": good.relative_to(v1_root).as_posix(), "case": "clean", "notes": "n2"},
    ]}), encoding="utf-8")
    out = tmp_path / "regression"
    index = build_regression(v1_root, out, cameras_json, trials_json=trials, log=lambda msg: None)
    assert json.loads((out / "regression_index.json").read_text(encoding="utf-8")) == index
    entries = index["trials"]
    assert entries["bad"]["status"] == "failed" and "unknown v1 layout" in entries["bad"]["error"]
    assert entries["good"]["status"] == "ok"
    assert entries["good"]["cameras"] == {f"cam0{n}": f"videos/good_cam0{n}.mp4" for n in (1, 2, 3, 4)}
    assert entries["good"]["v1_processed_dir"] == str(good / "processed")
    assert (entries["good"]["case"], entries["good"]["notes"]) == ("clean", "n2")
    assert (out / "good" / "calibration.json").exists()
