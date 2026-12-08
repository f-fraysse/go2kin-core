"""The pipeline runner: runs a trial through the stages, in order, inside one run folder.

A run folder holds everything one processing run read and wrote; its name is the run ID
(docs/formats/run_folder.md). The caller chooses the folder; the core knows nothing above it.
"""

from datetime import datetime


def new_run_id():
    """Run ID for a run started now: local time, format YYYY-MM-DDTHH-MM-SS (e.g. 2026-12-09T14-05-12).

    The format the app uses for run folder names. The core does not enforce it: any folder
    name is a valid run ID (tests and regression runs use descriptive names).
    """
    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
