"""Fingerprint of a stage run: one hash of everything that determines its output.

Two runs with the same fingerprint used the same input files, parameter values,
fixed values, method specification, model files and result-affecting library
versions, so they are expected to give the same output. Parameters and fixed
values enter by value only, never their source. What only describes how a run was
executed (device, workers, Python, NumPy, h5py, go2kin_core version) is
recorded in the run record but never enters the fingerprint. Neither do
parameters that only say where a model file is found (its URL): the model
file's hash stands for them. Each stage names those it leaves out.
"""

import hashlib
import json


def fingerprint(input_hashes, parameters, fixed, spec_version, model_hashes, library_versions):
    """SHA-256 of the canonical JSON of a run's determining inputs (ours).

    input_hashes     : dict name -> SHA-256 hex of each input file (e.g. camera ID -> video hash)
    parameters       : dict name -> parameter value (JSON-serialisable; values only, not their source)
    fixed            : dict name -> fixed value of the stage's method (JSON-serialisable; values only,
                       not their source); {} for a stage without fixed values
    spec_version     : str, version of the stage's method specification
    model_hashes     : dict name -> SHA-256 hex of each model file
    library_versions : dict library -> version string, only libraries that can change the result
    returns          : str, "sha256:" + 64 hex characters

    Canonical JSON: keys sorted, no whitespace, UTF-8, NaN not allowed.
    """
    payload = {
        "inputs": input_hashes,
        "parameters": parameters,
        "fixed": fixed,
        "spec_version": spec_version,
        "models": model_hashes,
        "libraries": library_versions,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
