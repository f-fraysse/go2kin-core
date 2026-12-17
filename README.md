# go2kin-core

go2kin-core (import name `go2kin_core`) is the processing core of [Go2Kin](https://github.com/f-fraysse/Go2Kin) v2, a multi-camera markerless motion capture pipeline: calibrated, synchronised GoPro videos in, 3D keypoints and kinematics out. Its contract is files: every stage has a documented file format, a documented function signature, a run record and tests. Inverse kinematics uses OpenSim, run in child processes only. Status: experimental, under development.

## Install

In a Python 3.11 environment, from the repository folder:

    pip install -e ".[dev]"

This installs the CPU build of ONNX Runtime (`onnxruntime`), which rtmlib requires. It runs everywhere, including CI, but the pose2d stage (2D pose) with `device="cuda"` refuses to run on it.

OpenCV is not pinned (rtmlib brings it in). The test suite was run with OpenCV 4.11.0 and 5.1.0 (Dec 2026); undistorted points agree to 3e-16 wherever both converge, but OpenCV 4.13+ and 5.x also converge on some points far outside the image that 4.11 leaves missing, so the ids record's `points_not_undistorted` can depend on the OpenCV version.

### GPU install

On a machine with an NVIDIA GPU, replace the CPU build with the GPU build after the install above:

    pip uninstall -y onnxruntime onnxruntime-gpu
    pip install onnxruntime-gpu==1.20.2

Uninstall both first: the two packages write the same `onnxruntime/` folder, so having both installed leaves a mix of files. The pose2d stage checks that the CUDA execution provider is active and raises if it is not; the run record names the ONNX Runtime package that was installed.

## Usage

    from go2kin_core.pipeline.runner import process_trial

    trial = r"D:\data\P01_walk_001"
    results = process_trial(
        videos={"cam01": trial + r"\videos\cam01.mp4", "cam02": trial + r"\videos\cam02.mp4"},
        calibration=trial + r"\calibration.json",
        sync=trial + r"\sync.json",
        output_dir=trial + r"\runs\2026-12-09T14-05-12",    # the run folder; its name is the run ID
        config={"pose2d": {"detection_interval": 1}},          # detector on every frame (default 4); or a config.json path, or None
    )
    results["pose2d"]["outcome"]                               # "ran" or "skipped"

The pipeline has five stages today: pose2d (detection and 2D pose, `pose2d.h5`); ids (association and tracking, `ids.h5`), which reads the calibration and the sync; pose3d (triangulation, `pose3d.h5`), which reads the calibration; pose3d_filt (gap fill and low-pass filter of the 3D points, `pose3d_filt.h5`), which reads `pose3d.h5` only; and ik (OpenSim inverse kinematics, `ik.h5` and the OpenSim files in `ik_opensim/`), which reads `pose3d_filt.h5` and one scaled model per person. The models are scaled from the run itself, by a separate call, so kinematics take two calls to `process_trial`:

    from go2kin_core.pipeline.ik_scale_step import ik_scale_model

    run = trial + r"\runs\2026-12-09T14-05-12"
    ik_scale_model(run, person=0, frames=(270, 290), output_dir=trial + r"\models\person0")   # a still stretch
    results = process_trial(videos, calibration, sync, run,                    # the same videos, calibration, sync
                            models={0: trial + r"\models\person0"})
    results["ik"]["outcome"]                                   # the first four stages skipped; "ran"

Without `models`, ik is `not run`. See `docs/formats/run_folder.md` and `docs/formats/ik_scale.md`. `stop_after="pose2d"` runs pose2d alone, without calibration or sync (`calibration=None, sync=None`).
