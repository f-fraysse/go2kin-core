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

## ids: association and tracking

| Name | Kind | Value | Unit | Reason / source | Defined in | Changed |
| --- | --- | --- | --- | --- | --- | --- |
| `duplicate_threshold` | parameter (default) | 0.1 | unitless: mean keypoint distance (px) over the square root of the larger box area (px) | Ours, empirical. Session 4b: among the 509 closest detection pairs of the five regression trials, the distances leave a gap from 0.033 to 0.144; a blind labelling of 31 pairs by Francois agreed with the rule on 30. | `pipeline/method_parameters.py` `DEFAULTS["ids"]["duplicate_threshold"]` | 2026-12-11, created |
| `pair_threshold_rad` | parameter (default) | 0.0076 | radians (small-angle): mean reprojection error of the shared association joints in both views, in pixels, divided by the focal length in pixels | Ours, empirical. 15 px at the 4K regression trials' median focal length (1978 px, 3840 × 2160); about 7.7 px at 1080p (f = 1008 px). Session 4b, in pixels: at 10, 15 and 20 px, frames with a wrong group in walk_001 numbered 2, 10 and 37; 15 px recovered most of the detections 10 px left unassigned. Expressed as an angle so that it does not depend on resolution, lens mode or zoom (decided 11 Dec 2026; value chosen by Francois on 11 Dec 2026, see the note below). To convert: pixels = value × focal length in pixels. | `pipeline/method_parameters.py` `DEFAULTS["ids"]["pair_threshold_rad"]` | 2026-12-11, created |
| `track_distance_m` | parameter (default) | 0.5 | metres, mean 3D distance over shared association joints | Ours, empirical. Session 4c: the same person moves at most 0.25 m between frames (50 and 100 fps); two different people are never closer than 1.65 m; any value from about 0.3 to 1.5 m gives the same tracks. | `pipeline/method_parameters.py` `DEFAULTS["ids"]["track_distance_m"]` | 2026-12-11, created |
| `track_memory_s` | parameter (default) | 1.0 | seconds | Ours, a choice (Francois, 10 Dec 2026), not a measured value. Session 4c: only a bystander hidden for up to 4.5 s is affected. | `pipeline/method_parameters.py` `DEFAULTS["ids"]["track_memory_s"]` | 2026-12-11, created |
| `min_time_seen_s` | parameter (default) | 0.1 | seconds; frames in which a track has a person, divided by the frame rate | Ours, empirical. Session 4c: the seven tracks that are not real people are seen for 0.02 to 0.08 s; the next shortest is 0.42 s. Decided after the test, not run in it. | `pipeline/method_parameters.py` `DEFAULTS["ids"]["min_time_seen_s"]` | 2026-12-11, created |
| `duplicate_keypoint_score` | fixed | 0.5 | pose model keypoint score | Ours, empirical. Session 4b: with keypoints above 0.5 true duplicates and pairs of real people separate; with 0.1 they overlap. Belongs with `duplicate_threshold`. | `pipeline/method_parameters.py` `FIXED["ids"]["duplicate_keypoint_score"]` | 2026-12-11, created |
| `joint_score` | fixed | 0.1 | pose model keypoint score | Ours. Used in every test of sessions 4a to 4c; not varied. First taken from RapidPoseTriangulation's visibility threshold. | `pipeline/method_parameters.py` `FIXED["ids"]["joint_score"]` | 2026-12-11, created |
| `min_shared_joints` | fixed | 3 | joints | Ours. Used in every test of sessions 4a to 4c; not varied. | `pipeline/method_parameters.py` `FIXED["ids"]["min_shared_joints"]` | 2026-12-11, created |
| `min_cameras` | fixed | 2 | cameras | The smallest number of views from which a 3D position can be computed. | `pipeline/method_parameters.py` `FIXED["ids"]["min_cameras"]` | 2026-12-11, created |
| `association_keypoints` | fixed (model facts) | the 12 limb joints of HALPE_26: shoulders, elbows, wrists, hips, knees, ankles | keypoint names | A fact of the pose model, not of the stage: the keypoints used to associate and track people. Ours: the 12 limb joints used in the association and tracking tests of sessions 4a to 4c (10 Dec 2026). The stage finds the facts file by the pose model's SHA-256 (from `records/pose2d.json`) and records the list under `fixed`. | `src/go2kin_core/models/rtmpose-x_…_20230606.json`, `association_keypoints` | 2026-12-11, created |
| `UNDISTORT_MAX_ITERATIONS` | fixed (numerical) | 100 | iterations | Iteration limit of OpenCV's iterative undistortion (`cv2.undistortPointsIter`). Session 4a Step 2: OpenCV's default of 5 left points far outside the image unconverged; with 100, points inside the image round-trip within 0.0002 px. | `methods/camera.py` `UNDISTORT_MAX_ITERATIONS` | 2026-12-11, created |
| `UNDISTORT_TOLERANCE_PX` | fixed (numerical) | 1e-12 | pixels | OpenCV stops when the re-distorted estimate is this close to the observed pixel. Session 4a Step 2. It is about the float64 round-off of a pixel coordinate, so in practice the iteration limit decides when the iteration stops. | `methods/camera.py` `UNDISTORT_TOLERANCE_PX` | 2026-12-11, created |
| `ROUND_TRIP_TOLERANCE_PX` | fixed (numerical) | 0.01 | pixels | An undistorted point distorted again must land this close to its observed pixel, else it is set to NaN. Session 4a: points inside the image came back within 0.0002 px (a 50× margin); the 7 points that did not converge, all outside the image and with scores 0.12–0.18, were 1.6 to 1722 px off. | `methods/camera.py` `ROUND_TRIP_TOLERANCE_PX` | 2026-12-11, created |

### Why the pair threshold is an angle

The pair cost is how far apart, on average, two detections' association joints land from the 3D points they triangulate to, in both views. Measured in pixels, the same geometric error is more pixels at a higher resolution or with a narrower lens (a longer focal length), so a threshold in pixels would have to change whenever the camera settings change. Dividing by the focal length turns the error into an angle (radians, for small angles), which stays the same whatever the resolution, lens mode or zoom.

How the value was chosen: the tests of session 4b set the threshold at 15 px. The evidence for 15 px (the 10, 15 and 20 px comparison) comes from walk_001, recorded at 3840 × 2160; the median focal length of the 4K regression cameras is 1978 px (1863 to 2109 px). 15 / 1978 = 0.0076 rad, rounded to two significant figures. Session 4b also applied 15 px to the two P01 trials, recorded at 1920 × 1080 with focal lengths of 1008 to 1195 px; there the default is tighter than in 4b, about 7.7 to 9.1 px.

What 0.0076 rad is in pixels (pixels = 0.0076 × focal length in pixels):

| Setting | Focal length (px) | Threshold (px) | Measured or computed |
| --- | --- | --- | --- |
| 3840 × 2160, cameras of walk_001, walk_multiperson_001, MTC_footy_mark_002 | 1863 – 2109 (median 1978) | 14.2 – 16.0 (15.0 at the median) | measured (calibrations) |
| 1920 × 1080, cameras of P01_test_new_sync, P01_180COD_001 | 1008 – 1195 | 7.7 – 9.1 | measured (calibrations) |
| 2704 × 1520 (2.7K), same lens mode as the 4K trials | 1393 | 10.6 | computed: 1978 × 2704 / 3840 |
| 2704 × 1520 (2.7K), same lens modes as the 1080p trials | 1419 – 1682 | 10.8 – 12.8 | computed: f × 2704 / 1920 |
| 3840 × 2160 (4K), same lens modes as the 1080p trials | 2015 – 2389 | 15.3 – 18.2 | computed: f × 3840 / 1920 |

The computed rows scale the focal length with the image width; they assume the lens mode crops the sensor the same way at each resolution, which has not been checked on the cameras.
