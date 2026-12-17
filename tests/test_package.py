import subprocess
import sys

import go2kin_core

# Modules whose import must not import opensim: the package, the runner (which imports every stage), the
# scaling step and the ik stage, which run OpenSim in child processes only, and the module that starts them.
OPENSIM_FREE_MODULES = ["go2kin_core", "go2kin_core.pipeline.runner", "go2kin_core.pipeline.ik_scale_step",
                        "go2kin_core.pipeline.ik_stage", "go2kin_core.pipeline.opensim_child"]


def test_version():
    assert go2kin_core.__version__ == "0.1.0.dev0"


def test_tiny_video_fixture(tiny_video, tmp_path):
    path = tiny_video(tmp_path / "v.mp4", n_frames=3)
    assert path.stat().st_size > 0


def test_opensim_is_not_imported_by_the_package_or_the_runner():
    # A child process: this test process may already hold opensim, imported by another test.
    code = ("import importlib, sys\n"
            f"for name in {OPENSIM_FREE_MODULES!r}:\n"
            "    importlib.import_module(name)\n"
            "print(sorted(m for m in sys.modules if m == 'opensim' or m.startswith('opensim.')))\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True)
    assert result.stdout.strip() == "[]"
