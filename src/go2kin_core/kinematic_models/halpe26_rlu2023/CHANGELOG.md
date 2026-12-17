# halpe26_rlu2023: changes from the source files

This folder binds the HALPE_26 keypoint set to the RajagopalLaiUhlrich2023 model. This file lists every difference between its files and the files they come from, with the reasons.

## 1. Sources

- **Keypoint locations, scaling and IK setups:** Pose2Sim (https://github.com/perfanalytics/pose2sim) at commit `87f252c`:
  - `Markers_Halpe26.xml`;
  - `Scaling_Setup_Pose2Sim_Halpe26.xml`;
  - `IK_Setup_Pose2Sim_Halpe26.xml`.

  Licence: BSD 3-Clause, in `LICENSE_Pose2Sim.txt`. The method is in Pagnon et al. 2022. The keypoint locations are not published or validated.
- **The model:** `RajagopalLaiUhlrich2023.osim` from opensim-org/opensim-models, `Models/Rajagopal/`, commit `d9b05d470b1a481c222372c85b75772faf8f7792`, SHA-256 `8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec`. Its credits and publications are written in the `.osim` itself (`<credits>`, `<publications>`):
  - Rajagopal et al. (2016);
  - Lai et al. (2017);
  - Uhlrich et al. (2022).

## 2. Changes made in September 2026 (Pose2Sim files ported to RajagopalLaiUhlrich2023)

Source: `CHANGELOG_Halpe26_to_RLU2023.md`, which sits beside the September files. They are `Markers_Halpe26_RLU2023_P2Sall.xml`, `Scaling_Setup_RLU2023_Halpe26.xml` and `IK_Setup_RLU2023_Halpe26.xml`.

**Markers (the P2Sall variant).**

- Every keypoint marker keeps its Pose2Sim bone-fixed location. The invariant is where the keypoint sits relative to the bone, i.e. the annotation bias.
- The pelvis, femur, tibia, calcn, toes, torso, humerus and radius frames are identical in Pose2Sim's model and RajagopalLaiUhlrich2023, so these markers are an exact copy.
- `Nose` and `Head` were re-expressed on the torso: the head origin is torso + [0, 0.51146, 0] at neutral neck. Both are removed here (section 3).
- Offsets of the copied markers from the RajagopalLaiUhlrich2023 joint centres (mm, right side, x anterior / y superior / z lateral):
  - RHip: -7.7, -2.9, +28.1 from the HJC (pelvis frame);
  - RKnee: -10.7, +10.6, +9.3 from the KJC (femur frame, zero pose);
  - RAnkle: +9.7, -8.0, +15.0 from the AJC (tibia frame).

**Scaling setup.**

- Removed the BodyScales lumbar1 to lumbar5: these bodies are absent from both models; the Pose2Sim setup is shared across its models.
- Removed the sacrum BodyScale from the pelvis measurement.
- Removed the `head` measurement (pairs Head–Nose and Head–Neck) and the manual Scale entry for head, which had apply = false. The head is part of the torso in RajagopalLaiUhlrich2023 and is scaled by the torso measurement (shoulder–hip pairs).
- The patella_r/l BodyScales were already in the thigh measurement. They are kept, and the bodies now exist.
- The marker placer's coordinate task L5_S1_Flex_Ext was renamed lumbar_extension. The marker placer has apply = false.
- Everything else was unchanged: weights, mass (69), time ranges and file paths.

**IK setup.**

- The IKCoordinateTask L5_S1_Flex_Ext was renamed lumbar_extension. It is kept as in Pose2Sim: weight 0.1, pulling towards the coordinate's default value of 0.
- Marker weights were unchanged (Nose and Head 0.1, Neck 0.2). Section 3 replaces them.
- model_file, marker_file and output paths were unchanged (Pose2Sim demo paths). Section 3 clears them.

Scale-factor multipliers relative to Pose2Sim, for identical keypoint data (September changelog):

| Measurement | Multiplier |
|---|---|
| thigh | x0.968 |
| shank | x0.979 |
| pelvis | x1.000 |
| torso | x1.000 |

The remaining thigh and shank differences come from the RajagopalLaiUhlrich2023 hip, knee and ankle joint locations, not from the markers.

## 3. Changes made by `tools/make_halpe26_rlu2023_binding.py` (December 2026, session 9d)

The script makes exactly these changes to the three September XML files and no other.

1. **Markers `Nose` and `Head` are removed**, with every pair, task and marker-placer task that names them. No marker pair names them. Reason: RajagopalLaiUhlrich2023 has no head body and no neck joint, so the six head keypoints of HALPE_26 get no IK task.
2. **The 20 remaining markers are renamed to the core's keypoint names**, in markers, pairs and tasks:
   - `Neck` → `neck`, `Hip` → `hip`;
   - `LShoulder` → `left_shoulder` and likewise for the other `L`/`R` markers.

   Locations, parent bodies and `fixed` flags are unchanged. Reason: the files use the names of the pose data, so no table of names sits between them.
3. **`scaling_setup.xml`:**
   - The model file and marker set file are the folder's own (`RajagopalLaiUhlrich2023.osim`, `markers.xml`), as bare file names.
   - The subject mass is -1. OpenSim then leaves the mass unscaled, and the scaling step sets it at run time.
   - The marker placer has apply = false.
   - No path to a marker data file or an output file is kept: they are `Unassigned`.
4. **`ik_setup.xml`:**
   - The 20 marker tasks have weight 1.
   - The coordinate task `lumbar_extension` is kept, towards 0 at weight 0.1.
   - No path to a model, marker data or output file is kept: they are `Unassigned`.

   The weights in the file are the defaults written out. The `ik` stage takes its weights from `pipeline/method_parameters.py`.

Changes added in session 9e (December 2026), made by the same script:

5. **`markers.xml`:** the root comment no longer says "head markers re-expressed on torso". Reason: the head markers are removed (change 1).
6. **`scaling_setup.xml`:** the ScaleTool is named `halpe26_rlu2023`, after the binding (it was `RajagopalLaiUhlrich2023_Halpe26_scaled`).
7. **`scaling_setup.xml`:**
   - The eight manual `Scale` entries (pelvis, patella, talus, toes, torso; all at apply = false) are removed.
   - `scaling_order` is `measurements` (it was `measurements manualScale`).

   Reason: the scaling step writes its own manual scales at run time (one per scaled body), and these entries were never applied.

Left as in the September files:

- Both time ranges, and the IK `results_directory` (`./`). These are placeholders: every run overwrites them.
- The marker placer's weights and its five coordinate tasks.
- The other XML comments.

## 4. The model

`RajagopalLaiUhlrich2023.osim` is unmodified: a byte-for-byte copy, checked against the SHA-256 in `binding.json` each time the binding is loaded. The `ik` stage changes the model at run time (unclamping, locking, removing forces) and records those changes in each run record. They are not part of this folder.
