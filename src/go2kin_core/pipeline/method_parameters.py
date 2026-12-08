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
        # Frames; detector run on every frame, so no box is propagated: session 2 spec and pose2d format page.
        "detection_interval": 1,
        # The detector and pose model v1 ran: rtmlib 0.0.16 tools/solution/body_with_feet.py:57 and :60.
        "detector_model": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                           "yolox_x_8xb8-300e_humanart-a39d44ed.zip"),
        "pose_model": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                       "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"),
    },
}

FIXED = {
    "pose2d": {
        # Unitless; propagated box = keypoint box enlarged 1.25x about its centre:
        # rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); inherited, unchecked.
        "box_expansion": {
            "value": 1.25,
            "source": "rtmlib 0.0.16 tools/solution/pose_tracker.py:105 (pose_to_bbox default); inherited, unchecked",
        },
    },
}
