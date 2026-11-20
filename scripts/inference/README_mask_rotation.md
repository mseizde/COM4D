# Mask-guided rigid rotation experiment

`postopt_rotation_from_masks.py` takes an existing rigid post-optimization output,
keeps its canonical mesh and depth-refined translations fixed by default, and
fits each frame's rotation to a 2D mask. It searches multiple cuboid-like
initial orientations, scores rasterized silhouettes by mask IoU, and penalizes
large changes in rotation and angular increment. `--convex-hull` makes scoring
faster for a cuboid; exported GLBs still use the full canonical mesh.

## Synthetic GT-mask oracle

The `cuboid_drop_eval_001003` inference-input masks are identical to the GT
`rigid_0` masks. This mode also uses the GT camera and the evaluator's saved
prediction-to-GT alignment. It is an **oracle diagnostic**, not a fair
inference-time result. It does not modify GT geometry or optimize translation,
scale, or the canonical shape.

```bash
cd /data/mseizde/com4d/COM4D
micromamba run -n com4d python scripts/inference/postopt_rotation_from_masks.py \
  --input-dir /data/mseizde/com4d/outputs/monst3r_probe/cuboid_drop_eval_001003/com4d_rigid_postopt_mapfine \
  --camera-metadata /mnt/mocap_b/work/com4d/datasets/synthetic/physics_compare/gt_raw/cuboid_drop_eval_001003/physics_metadata.json \
  --alignment-metadata /data/mseizde/com4d/outputs/monst3r_probe/cuboid_drop_eval_001003/com4d_rigid_postopt_mapfine/eval_reconstruction/metrics.json \
  --masks-dir /mnt/mocap_b/work/com4d/datasets/synthetic/physics_compare/inference_input/cuboid_drop_eval_001003/masks \
  --output-dir /data/mseizde/com4d/outputs/monst3r_probe/cuboid_drop_eval_001003/com4d_rigid_postopt_mask_rotation_oracle \
  --object-id 000 --convex-hull
```

Then run `scripts/eval/evaluate_reconstruction.py` against the new output using
the same options as the baseline. The output includes `summary.json`,
`mask_rotation_poses.csv`, and `dynamic/object_000/frame_*.glb`.

## Inference-space diagnostic

Instead of `--camera-metadata` and `--alignment-metadata`, pass
`--monst3r-dir`. This uses MonST3R cameras and needs predicted masks for an
inference-time result. `--auto-mask-scale` and `--align-mask-centers` are
explicit calibration options for cases where the existing geometry and
translations do not project onto the masks. They change geometry scale or
translation respectively, so runs using them are no longer rotation-only.
On the tested cuboid, these options improved MonST3R mask overlap but worsened
GT reconstruction metrics substantially; use them for diagnosis, not as the
recommended output.

The rasterizer scores a full object silhouette. A visible-only target mask can
penalize correctly rendered pixels hidden by other scene objects. For strong
occlusion, add a scene visibility mask or depth-aware occlusion test before
using the score for training or evaluation.

## Angular-velocity motion model

Add `--motion-model angular_velocity` to the oracle command above and choose a
new `--output-dir`, for example
`com4d_rigid_postopt_mask_velocity_increment_oracle`. This integrates the
previous SO(3) rotation increment to propose the next orientation:

```text
omega[t-1] = fps * Log(R[t-1] R[t-2]^T)
R_pred[t] = Exp(omega[t-1] / fps) R[t-1]
```

The mask search then optimizes a correction to the current rotation increment
in so(3). The objective penalizes changes in the increment more than nonzero
rotation speed. The original
pose-hold model remains the default. `--fps` controls exported angular
velocities in rad/s; the supplied frames are treated as consecutive.
`mask_rotation_poses.csv` contains `angular_velocity_x/y/z` in rad/s.

On the 48-frame `cuboid_drop_eval_001003` **GT-mask oracle**, the angular-
velocity model raised mean mask IoU from 0.3910 to 0.4133 and aligned object
bbox IoU from 0.3618 to 0.4166. Aligned Chamfer moved from 0.1576 to 0.1549.
With velocity smoothness weights set equal to the pose model weights
(`--velocity-speed-weight 0.4 --velocity-accel-weight 0.15`), mean mask IoU
was 0.4068, aligned Chamfer 0.1553, and aligned bbox IoU 0.4148.
These are one-sequence results with GT masks, GT camera, and prediction-to-GT
alignment; they do not establish an inference-time or general training gain.
This option changes the post-optimization tracker, not the COM4D network's
training target or output representation.
