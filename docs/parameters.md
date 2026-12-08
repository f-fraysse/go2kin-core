# Parameters

Values that affect results: method parameters (set in a stage's config, recorded under `parameters` in its run record) and fixed values (constants in the code, recorded under `fixed` or `models`). Each row gives the unit and the reason. "Inherited, unchecked" means the value is copied from the software v1 ran, so that the regression comparison holds; it has not been tested for this pipeline. Changing a value updates its row in the same commit, with the date and the reason.

## pose2d: detection and 2D pose

| Name | Kind | Value | Unit | Reason / source | Defined in | Changed |
| --- | --- | --- | --- | --- | --- | --- |
| `detection_interval` | parameter (default) | 1 | frames | Detector on every frame, so no box is propagated (session 2 spec; pose2d format page). | `pipeline/method_parameters.py` `DEFAULTS["pose2d"]["detection_interval"]` | 2026-12-03, created |
| `detector_model` | parameter (default) | YOLOX-x HumanArt, `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip` | — | The detector v1 ran: rtmlib 0.0.16 `tools/solution/body_with_feet.py:57`. | `pipeline/method_parameters.py` `DEFAULTS["pose2d"]["detector_model"]` | 2026-12-08, created |
| `pose_model` | parameter (default) | RTMPose-x HALPE_26, `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip` | — | The pose model v1 ran: rtmlib 0.0.16 `tools/solution/body_with_feet.py:60`. | `pipeline/method_parameters.py` `DEFAULTS["pose2d"]["pose_model"]` | 2026-12-08, created |
| `box_expansion` | fixed | 1.25 | unitless (factor on box width and height about its centre) | Inherited, unchecked: rtmlib 0.0.16 `tools/solution/pose_tracker.py:105`, `pose_to_bbox` default. Used only for boxes propagated between detection frames. | `pipeline/method_parameters.py` `FIXED["pose2d"]["box_expansion"]` | 2026-12-03, created |
| RTMPose box padding | fixed (in rtmlib) | 1.25 | unitless (factor on box width and height about its centre) | Inherited, unchecked: rtmlib 0.0.16 `tools/pose_estimation/rtmpose.py:61`, `bbox_xyxy2cs(bbox, padding=1.25)`. Applied by rtmlib to every box before cropping. | rtmlib; recorded in `models/rtmpose-x_…_20230606.json`, `preprocessing.bbox_padding` | 2026-12-03, created |
| Detector score threshold | fixed (in rtmlib) | 0.3 | detector score (sigmoid(class) x sigmoid(objectness)) | Inherited, unchecked: rtmlib 0.0.16 `tools/object_detection/yolox.py:177`, boxes kept where score > 0.3 (NMS-in-graph branch). | rtmlib; recorded in `models/yolox_x_…_a39d44ed.json`, `filtering.rtmlib_score_threshold` | 2026-12-03, created |
