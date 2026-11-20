# COM4D Scripts Map

This directory contains small entrypoints around inference preprocessing,
evaluation, and debugging. Prefer the scripts listed here over ad-hoc direct
calls to lower-level helpers.

## Physics Evaluation

- `eval/run_physics_comparison.py`: run a base-vs-physics comparison on one synthetic physics case.
- `eval/run_physics_statistical_eval.py`: run multi-sample, multi-model physics/reconstruction evaluation.
- `eval/prepare_physics_inference_input.py`: convert a generated physics sample into an inference input folder.
- `eval/evaluate_physics.py`: compute physics metrics for generated outputs.
- `eval/evaluate_reconstruction.py`: reconstruction metrics.
- `eval/render_prediction_gifs.py`: backfill prediction GIFs; with GT camera/alignment metadata it also writes three-panel diagnostic, aligned-orbit, and faded-prediction + GT-wireframe artifacts.
- `eval/run_benchmark.py`: combine reconstruction and physics evaluation.

### Trajectory alignment comparison

`evaluate_reconstruction.py --alignment similarity` fits one full Sim(3) to
all matched object centers across the sequence. `--alignment yaw_similarity`
fits translation, positive uniform scale, and only rotation about the shared
up axis (`--alignment-up-axis y`, the decoder convention, by default). Both
apply one transform to every predicted object/frame. For example, from the
repository root, evaluate the same exports in separate output directories:

```bash
python scripts/eval/evaluate_reconstruction.py --pred-dir PRED --gt-dir GT \
  --alignment similarity --output-dir RESULTS/full_sim3
python scripts/eval/evaluate_reconstruction.py --pred-dir PRED --gt-dir GT \
  --alignment yaw_similarity --alignment-up-axis y --output-dir RESULTS/yaw_sim3
```

Prediction and GT must already share an up-axis convention. The flag selects
the allowed rotation axis; it does not convert coordinates. For right-handed
Z-up GT, one possible fixed conversion to Y-up is `(x, y, z) -> (x, z, -y)`
(a -90-degree rotation about X). Apply the chosen conversion consistently to
GT meshes, trajectory positions, and world-frame pose rotations. Camera
extrinsics must also be converted if used for rendering. A plain Y/Z swap
is a reflection, not a rotation. Do not rotate data that was already converted.

Standalone physics evaluation uses `--trajectory-alignment yaw_similarity
--alignment-up-axis y` (default: `--trajectory-alignment similarity`). Its
`--metadata-up-axis` only controls metadata support checks, not coordinate
conversion; set it to `y` for converted Y-up metadata. Reconstruction JSON and
physics JSON/CSV record the chosen alignment and yaw axis.

The reconstruction batch and inference-ablation runners accept `--alignment
yaw_similarity --alignment-up-axis y`. The statistical runner accepts
`--recon-alignment yaw_similarity --recon-alignment-up-axis y`. The latter two
also select yaw-only trajectory fitting for physics metrics when reconstruction
uses yaw alignment; other reconstruction modes retain full-Sim(3) physics
alignment. Use separate evaluation roots for comparisons and `--force-metrics`
where supported when reusing existing runs, to avoid loading earlier scores.

Yaw is unobservable for purely vertical/stationary center tracks; the solver
chooses zero yaw when horizontal correlation vanishes. Stationary source tracks
use unit scale. Fits without a positive scale optimum are rejected. The shared
Python helper retains its historical Z-axis default; evaluators explicitly
pass their Y-up default.

## Room/Layout Priors

These are experimental inference-time geometry/layout utilities:

- `inference/add_room_constraints.py`: attach room/floor/wall constraint inputs.
- `inference/optimize_layout_prior.py`: optimize object layout against priors.
- `inference/layout_prior_debug.py`: inspect/debug layout-prior inputs and outputs.
- `inference/eval_3dfront_geometry_priors.py`: evaluate room geometry prior signals.

Keep these separate from training. They are for inference-time layout priors and
debugging, not for the new physics spatio-temporal training path.

## External Geometry Preprocessors

These scripts bridge COM4D inputs to separate environments/repos:

- `inference/run_geometrycrafter_preprocess.py`
  - run with `micromamba run -n geometrycrafter`
  - writes GeometryCrafter depth/point/normal priors
- `inference/run_vggt_preprocess.py`
  - run with `micromamba run -n vggt`
  - writes VGGT camera/depth/track priors
- `inference/run_hyworld_preprocess.py`
  - run with `micromamba run -n hyworld2`
  - writes HY-World/WorldMirror priors
- `inference/export_vggt_previews.py`: preview/export helper for VGGT outputs.

These files intentionally stay under `scripts/inference/` because they prepare
inference inputs or priors. They should not be mixed into the training dataset
generation path.

## General Image/Mask Utilities

- `inference/extract_frames.py`
- `inference/pad_to_square.py`
- `inference/resize_images.py`
- `inference/center_by_mask_union.py`
- `inference/apply_mask_combinations.py`
- `inference/gsam.py`

These are generic preprocessing helpers used by inference workflows.
