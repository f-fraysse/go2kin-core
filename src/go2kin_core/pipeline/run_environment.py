"""What the run records of every stage say about where and when a stage ran: time, git state,
package versions. Recorded only; none of it enters a fingerprint.
"""

import importlib.metadata
import subprocess
from datetime import datetime
from pathlib import Path

import go2kin_core


def now():
    """The current local time, with its UTC offset."""
    return datetime.now().astimezone()


def distribution_version(name):
    """Version of an installed distribution (pip package name), or None if it is not installed."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def command_output(args):
    """stdout of a command, stripped, or None if it cannot run or fails."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_state():
    """(commit, dirty) of the git checkout go2kin_core runs from; (None, None) if not a checkout."""
    folder = str(Path(go2kin_core.__file__).resolve().parent)
    commit = command_output(["git", "-C", folder, "rev-parse", "HEAD"])
    if not commit:
        return None, None
    status = command_output(["git", "-C", folder, "status", "--porcelain", "--untracked-files=no"])
    return commit, None if status is None else bool(status)
