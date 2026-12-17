"""The shared OpenSim child: the file sink is removed before any job, and failures and timeouts are reported.
These tests run OpenSim (in child processes)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from go2kin_core.formats.kinematic_binding import find_kinematic_binding
from go2kin_core.pipeline.opensim_child import run_opensim_child

REPO = Path(__file__).resolve().parents[2]
JOBS = "tests.pipeline.opensim_jobs"


@pytest.fixture
def jobs_importable(monkeypatch):
    """The child imports the test jobs from the repository root."""
    monkeypatch.setenv("PYTHONPATH", str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))


@pytest.fixture
def model_folder(tmp_path):
    """A copy of the binding's model in a folder of its own (OpenSim would write opensim.log there)."""
    folder = tmp_path / "model"
    folder.mkdir()
    shutil.copy2(find_kinematic_binding("halpe26_rlu2023").model_file, folder / "model.osim")
    return folder


def test_the_file_sink_is_removed_before_the_job(tmp_path, model_folder, jobs_importable):
    work = tmp_path / "work"
    work.mkdir()
    cwd = os.getcwd()
    report = run_opensim_child(f"{JOBS}:load_model", "load", work, {"model": str(model_folder / "model.osim")},
                               300, "test")
    assert report == {"command": "load"}
    assert os.getcwd() == cwd
    assert not list(tmp_path.rglob("opensim.log"))
    assert "opensim" not in sys.modules


def test_without_the_bootstrap_the_same_job_writes_opensim_log(tmp_path, model_folder, jobs_importable):
    # The control: the job alone leaves a log, so the test above can fail.
    work = tmp_path / "work"
    work.mkdir()
    job = work / "load_job.json"
    job.write_text('{"model": "%s", "result": "%s"}' % ((model_folder / "model.osim").as_posix(),
                                                        (work / "load_result.json").as_posix()), encoding="utf-8")
    code = f"from {JOBS} import load_model\nload_model('load', r'{job}')\n"
    subprocess.run([sys.executable, "-c", code], cwd=work, capture_output=True, timeout=300, check=True)
    assert list(tmp_path.rglob("opensim.log"))


def test_a_failed_job_says_what_opensim_said(tmp_path, jobs_importable):
    with pytest.raises(RuntimeError, match=r"(?s)^who: OpenSim boom failed \(exit code 3\)\. OpenSim said:\n"
                                           r".*Error: the test job failed on purpose"):
        run_opensim_child(f"{JOBS}:fail", "boom", tmp_path, {}, 300, "who")


def test_a_job_past_its_time_is_stopped(tmp_path, jobs_importable):
    with pytest.raises(RuntimeError, match=r"^who: OpenSim nap did not finish in 3 s$"):
        run_opensim_child(f"{JOBS}:sleep", "nap", tmp_path, {"seconds": 60}, 3, "who")
