# Parameters

Values that affect results: method parameters (set in a stage's config, recorded under `parameters` in its run record) and fixed values (constants in the code, recorded under `fixed` or `models`). Each row gives the unit and the reason. "Inherited, unchecked" means the value is copied from the software v1 ran, so that the regression comparison holds; it has not been tested for this pipeline. Changing a value updates its row in the same commit, with the date and the reason.

## pose2d: detection and 2D pose

| Name | Kind | Value | Unit | Reason / source | Defined in | Changed |
| --- | --- | --- | --- | --- | --- | --- |
| `detection_interval` | parameter (default) | 1 | frames | Detector on every frame, so no box is propagated (session 2 spec; pose2d format page). | `pipeline/pose2d_stage.py` `DEFAULT_DETECTION_INTERVAL` | 2026-12-03, created |
| `box_expansion` | fixed | 1.25 | unitless (factor on box width and height about its centre) | Inherited, unchecked: rtmlib 0.0.16 `tools/solution/pose_tracker.py:105`, `pose_to_bbox` default. Used only for boxes propagated between detection frames. | `pipeline/pose2d_stage.py` `BOX_EXPANSION` | 2026-12-03, created |
| RTMPose box padding | fixed (in rtmlib) | 1.25 | unitless (factor on box width and height about its centre) | Inherited, unchecked: rtmlib 0.0.16 `tools/pose_estimation/rtmpose.py:61`, `bbox_xyxy2cs(bbox, padding=1.25)`. Applied by rtmlib to every box before cropping. | rtmlib; recorded in `models/rtmpose-x_…_20230606.json`, `preprocessing.bbox_padding` | 2026-12-03, created |
| Detector score threshold | fixed (in rtmlib) | 0.3 | detector score (sigmoid(class) x sigmoid(objectness)) | Inherited, unchecked: rtmlib 0.0.16 `tools/object_detection/yolox.py:177`, boxes kept where score > 0.3 (NMS-in-graph branch). | rtmlib; recorded in `models/yolox_x_…_a39d44ed.json`, `filtering.rtmlib_score_threshold` | 2026-12-03, created |
