"""Every number and choice the core's methods use, in one place.

What belongs here: the settable defaults of the methods (DEFAULTS, overridden by the
user's config.json) and their fixed values (FIXED, written to each run record under
`fixed`; their values, not their sources, enter the stage's fingerprint). Each entry carries its unit and its reason (P14); the same value, unit and
reason are in docs/parameters.md.

What does not belong here: execution settings (device, workers: call arguments, never
in the config), file names, and library lists (the fingerprint's libraries are a
property of the fingerprint, defined in the stage).

DEFAULTS : section (stage) name -> parameter name -> default value
FIXED    : section (stage) name -> name -> {"value", "source"}, as written to the run record
"""

DEFAULTS = {
    "pose2d": {
        # Frames; the detector runs on frames 0, 4, 8, ...; on the frames in between, each pose's box is rebuilt from
        # its keypoints in the previous frame (our rule, session 6b; at 1 no box is rebuilt). 4 is the value Go2Kin v1
        # ran (session 5c). Ours, empirical: sessions 6a and 6b, against interval 1 on the five regression trials
        # (2 to 4 cameras, 50 and 100 fps): every main subject's track matches one to one and no group mixes two
        # persons; the 3D points differ by 4.7 mm (median) and 22.5 mm (95th percentile), inside the triangulation
        # residual (median 13 to 16 mm); pose2d runs 2.3 to 3.2 times faster (RTX 4060) and 2.2 times faster
        # (RTX 5070). Cost: a person who enters between two detector frames is seen up to 3 frames late (60 ms at
        # 50 fps). Francois, 14 Dec 2026.
        "detection_interval": 4,
        # The detector and pose model v1 ran: rtmlib 0.0.16 tools/solution/body_with_feet.py:57 and :60.
        "detector_model": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                           "yolox_x_8xb8-300e_humanart-a39d44ed.zip"),
        "pose_model": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                       "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"),
    },
    "ids": {
        # Unitless (mean keypoint distance, px, over the square root of the larger box area, px); ours, empirical:
        # session 4b, the 509 closest detection pairs of the five regression trials leave a gap from 0.033 to
        # 0.144; a blind labelling of 31 pairs by Francois agreed with the rule on 30.
        "duplicate_threshold": 0.1,
        # Radians: the mean exact angle, at each camera, between the observed ray of a shared association joint and
        # the direction to its two-view triangulation (session 4k, 14 Dec 2026; before, the normalised reprojection
        # error, which overstates the angle away from the image centre). Ours, empirical: 15 px at the image centre
        # at the 4K regression trials' median focal length (1978 px, 3840 x 2160), about 8.4 px at 1080p
        # (f = 1103 px). Session 4b, in px: at 10, 15, 20 px, 2, 10, 37 frames of walk_001 had a wrong group
        # (value chosen by Francois, 11 Dec 2026). Unchanged with the exact angle (Francois, 14 Dec 2026): the
        # test is the same at the image centre and looser away from it; session 4k Part A found no pair lost,
        # 191 gained and no group joining two persons on the five regression trials (known effect: in walk_001 the
        # equipment stand, 14 m away, becomes a third track seen in 6 frames). A threshold in metres was tested in
        # session 4j and not adopted: a correct pair's cost in metres grows with distance.
        "pair_threshold_rad": 0.0076,
        # Metres (mean 3D distance over shared association joints); ours, empirical: session 4c, the same person
        # moves at most 0.25 m between frames (50 and 100 fps), two people are never closer than 1.65 m, and any
        # value from about 0.3 to 1.5 m gives the same tracks.
        "track_distance_m": 0.5,
        # Seconds; ours, a choice (Francois, 10 Dec 2026), not a measured value: session 4c, only a bystander
        # hidden for up to 4.5 s is affected.
        "track_memory_s": 1.0,
        # Seconds (frames in which a track has a person / frame rate); ours, empirical: session 4c, the seven
        # tracks that are not real people are seen for 0.02 to 0.08 s, the next shortest for 0.42 s. Decided
        # after the test, not run in it.
        "min_time_seen_s": 0.1,
    },
    "pose3d": {
        # Metres (mean distance from the 3D point to the rays of a set's cameras); provisional. 100 mm is the
        # inlier limit of mc_reconstruction (CAMERA, University of Bath); Pose2Sim's default (15 px, at 1080p and
        # 5.3 m, the median camera distance of our trials) is about 70 mm. Session 5d could not separate the two
        # (two of its four 4-camera trials were out of sync). To be set on datasets with reference data.
        "residual_threshold_m": 0.100,
        # Cameras; provisional. Smallest set = min(min_cameras_to_solve, cameras available for the point): two
        # cameras cannot check themselves, three can detect a fault but not say which camera is wrong, four or more
        # can. Session 5d: every gross error came from a point solved from 2 cameras while more were available.
        # Pose2Sim's min_cameras_for_triangulation is 2 and applies to every point. Named min_cameras until
        # 17 Dec 2026 (renamed to pair with pose3d_filt's min_cameras_to_keep; value and rule unchanged).
        "min_cameras_to_solve": 3,
    },
    "pose3d_filt": {
        # Hz, the nominal single-pass cut-off of the Butterworth low-pass. A sensible default, not a measured optimum
        # (Francois, 15 Dec 2026). The value OpenCap applies to 2D keypoints when it detects gait; Pose2Sim's default
        # is 6. Not corrected for the second pass, as in both tools: the -3 dB point of the whole filter is about
        # 9.6 Hz at 100 fps. To be supported on public datasets against marker data.
        "cutoff_hz": 12.0,
        # Seconds, the longest gap filled by linear interpolation. OpenCap fills gaps shorter than 0.2 s; Pose2Sim's
        # default of 20 frames is 0.2 s at 100 fps. In seconds so that it does not depend on the frame rate.
        "max_gap_s": 0.2,
        # Cameras; provisional. A point of pose3d.h5 solved from fewer cameras is set missing before the gap fill.
        # The minimum applied is min(min_cameras_to_keep, cameras of the trial), so a 2-camera recording keeps its
        # points. Two cameras cannot check themselves (see pose3d's min_cameras_to_solve). Session 7a: 87 % of the
        # frame-to-frame jumps above 15 m/s were on points solved from 2 cameras. Applied before the gap fill and
        # the filter, so that the filter does not spread a 2-camera fault into its neighbours and short stretches
        # are filled from points seen by 3 or more cameras. 2 keeps every solved point. Ours (Francois,
        # 17 Dec 2026). To be supported on public datasets against marker data.
        "min_cameras_to_keep": 3,
    },
}

FIXED = {
    "pose2d": {
        # Unitless; a box rebuilt between detector frames is enlarged 1.25x about its centre (methods/boxes.py,
        # propagated_boxes, our rule since session 6b). The value of rtmlib 0.0.16
        # tools/solution/pose_tracker.py:105 (pose_to_bbox default); inherited, unchecked.
        "box_expansion": {
            "value": 1.25,
            "source": "the value of rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); "
                      "inherited, unchecked; used in our rule for boxes rebuilt between detector frames "
                      "(session 6b)",
        },
        # Pose model keypoint score; only keypoints scoring at least this build a box rebuilt between detector
        # frames. Ours, empirical: the value pose3d uses as its keypoint gate (FIXED["pose3d"]["keypoint_score"]),
        # set here separately so that the two stages stay independent. Session 6b, P01_test_new_sync cam01 (the
        # subject cut by the image edge), detection interval 4: 41 of the subject's detections more than 100 px
        # from interval 1's with the previous rule (all keypoints, not clipped), 5 with this one.
        "box_keypoint_score": {
            "value": 0.3,
            "source": "ours, empirical: the value pose3d uses as its keypoint gate (FIXED[\"pose3d\"]"
                      "[\"keypoint_score\"]), set separately so that the two stages stay independent; session 6b, "
                      "P01_test_new_sync cam01 (the subject cut by the image edge), detection interval 4: 41 of the "
                      "subject's detections more than 100 px from interval 1's with the previous rule (all "
                      "keypoints, not clipped), 5 with this one",
        },
    },
    "ids": {
        # Pose model keypoint score; ours, empirical: session 4b, with keypoints above 0.5 true duplicates and
        # pairs of real people separate, with 0.1 they overlap. Belongs with duplicate_threshold.
        "duplicate_keypoint_score": {
            "value": 0.5,
            "source": "ours, empirical: session 4b, keypoints above 0.5 separate true duplicates from pairs of "
                      "real people; with 0.1 they overlap",
        },
        # Pose model keypoint score; ours: used in every test of sessions 4a to 4c, not varied; first taken from
        # RapidPoseTriangulation's visibility threshold.
        "joint_score": {
            "value": 0.1,
            "source": "ours: used in every test of sessions 4a to 4c, not varied; first taken from "
                      "RapidPoseTriangulation's visibility threshold",
        },
        # Joints; ours: used in every test of sessions 4a to 4c, not varied.
        "min_shared_joints": {
            "value": 3,
            "source": "ours: used in every test of sessions 4a to 4c, not varied",
        },
        # Cameras; the smallest number of views from which a 3D position can be computed.
        "min_cameras": {
            "value": 2,
            "source": "the smallest number of views from which a 3D position can be computed",
        },
    },
    "pose3d": {
        # Pose model keypoint score; a camera is not used for a keypoint that scores below this. Pose2Sim's default
        # (likelihood_threshold_triangulation), the value Go2Kin v1 ran, and the value of sessions 5c and 5d.
        "keypoint_score": {
            "value": 0.3,
            "source": "Pose2Sim's default (likelihood_threshold_triangulation), the value Go2Kin v1 ran, and the "
                      "value of sessions 5c and 5d",
        },
    },
    "pose3d_filt": {
        # Order of the single-pass Butterworth filter, run forward and backward. As implemented in Pose2Sim and
        # OpenCap (both call it order 4).
        "filter_order": {
            "value": 2,
            "source": "as implemented in Pose2Sim and OpenCap (both call it order 4): a 2nd-order Butterworth "
                      "low-pass run forward and backward",
        },
        # Samples; the shortest fragment filtfilt accepts with its default padding for this filter (padding
        # 3 x (filter_order + 1) = 9 samples, and filtfilt needs more than that).
        "min_fragment_samples": {
            "value": 10,
            "source": "the shortest fragment scipy.signal.filtfilt accepts with its default padding for this filter "
                      "(3 x (filter_order + 1) = 9 samples, and it needs more than that)",
        },
    },
    # The scaling step (pipeline/ik_scale_step.py), not a pipeline stage: no DEFAULTS section, no config.
    # Its fixed choices, written to the record under `fixed`; methods/ik_scale_methods.py.
    "ik_scale": {
        # A choice of method: the mean over the frames of each frame's pair distance.
        "pair_distance": {
            "value": "mean of the per-frame distances, not the distance between mean positions",
            "source": "session 9e prompt; session 9a: OpenSim's ScaleTool averages the same way (its own factors "
                      "equal ours to 4.7e-6)",
        },
        # A choice of method: which frames of the range a pair uses.
        "pair_frames": {
            "value": "frames of the range where both keypoints have state 1 or 2",
            "source": "session 9e prompt",
        },
        # A choice of method: the spread reported for each pair (sd_m).
        "distance_sd": {
            "value": "sample standard deviation, n - 1 in the denominator; null below 2 frames",
            "source": "ours, as session 9a computed it (numpy nanstd, ddof=1)",
        },
        # A choice of method: how a measurement's pairs give its factor.
        "factor": {
            "value": "mean of the ratios (measured / model) of the measurement's pairs that have at least one frame",
            "source": "session 9e prompt; left and right pooled this way (each measurement of the shipped binding "
                      "holds the left and the right pair)",
        },
        # A choice of method: one factor per body, the same on its three axes.
        "axes": {
            "value": "X Y Z",
            "source": "session 9e prompt: one factor per body on X, Y and Z alike, applied by ScaleTool as manual "
                      "scale factors",
        },
        # A choice of method: OpenSim's marker placer stays off; keypoint locations scale with their bone.
        "marker_placement": {
            "value": False,
            "source": "session 9e prompt: keypoint locations scale with their bone and are not moved",
        },
        # Dimensionless (scale factors) and kg (mass): how far the scaled model may differ from what was asked.
        # ScaleTool writes the model with 20 significant digits, so a correct run agrees to about 1e-15.
        "check_tolerance": {
            "value": 1e-6,
            "source": "session 9e prompt (success is checked to 1e-6); far above the round-off of a correct run "
                      "(about 1e-15), far below any real scaling error",
        },
    },
}
