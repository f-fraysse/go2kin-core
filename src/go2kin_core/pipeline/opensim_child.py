"""OpenSim jobs in a child process: the one mechanism the scaling step and the ik stage share.

run_opensim_child starts `sys.executable` with a short bootstrap whose working folder is a temporary
folder given by the caller. The bootstrap imports opensim, calls opensim.Logger.removeFileSink() before
anything else (OpenSim changes the working folder while it loads a model and would write opensim.log
beside it, e.g. into the package's binding folder), then calls the job's function. The job reads its
paths from a JSON file and writes its report to job["result"].

So the calling process never imports OpenSim and never has its working folder changed, OpenSim's
console output reaches the caller only in the error of a failed job, and a crash of OpenSim's Python
bindings cannot take the caller down. This module does not import opensim itself.
"""

import json
import subprocess
import sys
from pathlib import Path

# Lines of OpenSim's output put in the error of a failed child: enough for a traceback and the tool's errors.
ERROR_LINES = 30

# The child's program: the file sink is removed before the job's module is even imported.
_BOOTSTRAP = ("import importlib, sys\n"
              "import opensim\n"
              "opensim.Logger.removeFileSink()\n"
              "module, function = sys.argv[1].split(':')\n"
              "getattr(importlib.import_module(module), function)(*sys.argv[2:])\n")


def said(output):
    """What OpenSim said, for an error message: its error lines and the end of the output."""
    lines = [line for line in output.splitlines() if line.strip() and "couldn't find file" not in line.lower()]
    errors = [line for line in lines if "error" in line.lower() or "exception" in line.lower()]
    tail = lines[-ERROR_LINES:]
    return "\n".join(dict.fromkeys(errors[-ERROR_LINES:] + tail))   # errors first, no line twice


def run_opensim_child(target, command, folder, job, timeout_s, who):
    """Run one OpenSim job in a child process whose working folder is `folder`; return its report.

    target    : "module:function" of the job; called as function(command, job_file) in the child, after
                opensim.Logger.removeFileSink()
    command   : str, the job's command (the function decides what it means)
    folder    : absolute path of a temporary folder: the child's working folder; the job and report files go there
    job       : dict of the job's arguments (JSON-ready); the report path is added as job["result"]
    timeout_s : seconds, or None for no limit; a child still running then is stopped and the call fails
    who       : the caller's name, first word of every error message (e.g. "ik_scale", "ik")
    returns   : the report, the JSON the job wrote to job["result"]
    Raises RuntimeError with what OpenSim said if the child fails, writes no report, or runs out of time.
    """
    folder = Path(folder)
    job = dict(job, result=str(folder / f"{command}_result.json"))
    job_file = folder / f"{command}_job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    try:
        result = subprocess.run([sys.executable, "-c", _BOOTSTRAP, target, command, str(job_file)], cwd=folder,
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"{who}: OpenSim {command} did not finish in {timeout_s} s") from e
    result_file = Path(job["result"])
    if result.returncode != 0 or not result_file.is_file():
        raise RuntimeError(f"{who}: OpenSim {command} failed (exit code {result.returncode}). OpenSim said:\n"
                           f"{said(result.stdout + result.stderr)}")
    return json.loads(result_file.read_text(encoding="utf-8"))
