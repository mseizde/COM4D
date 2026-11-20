# Synthetic Physics Dataset

Use `generate_physics_dataset.py` as the main entrypoint. It runs PyBullet metadata generation, Blender RGB rendering, and COM4D preprocessing for the supported physics scenarios.

Supported scenario labels include `two_ball_collision`, `ball_drop`, `rolling_occluder`, `wall_impact`, `cuboid_drop`, `cuboid_tip`, `cube_slide`, `table_edge_fall`, `stacked_cuboids`, `rigid_push`, and `cylinder_ramp`. The `two_ball_collision` name is kept as a scenario label because it describes that specific case.

## Generate Dataset

```bash
cd /data/mseizde/com4d/COM4D

micromamba run -n com4d python datasets/synthetic/physics/generate_physics_dataset.py \
  --num-samples 100 \
  --num-frames 48 \
  --workers 4 \
  --preprocess-workers 4 \
  --device GPU \
  --gpu-ids 0,1,2,3 \
  --num-points 8192 \
  --json-output /data/mseizde/com4d/COM4D/dataset_json/physics.json \
  --processed-root /data/mseizde/com4d/datasets/processed/physics/processed \
  --overwrite
```

`generate_physics_dataset.py` passes `--include-parts` to `preprocess_physics_outputs.py` automatically. The preprocessing step writes `points.npy` with composed `object` samples and explicit per-object `parts`, which is what the spatio-temporal physics batches expect.

## Main Files

- `generate_physics_dataset.py`: end-to-end dataset generator.
- `run_physics_pipeline.py`: generate one raw sample folder.
- `generate_physics_metadata.py`: PyBullet trajectory and collision metadata.
- `simulate_physics_scenario.py`: scenario definitions and simulation.
- `render_physics_outputs.py`: Blender rendering for a raw sample.
- `preprocess_physics_outputs.py`: convert raw samples into COM4D training JSON and `points.npy`; supports spheres, boxes, cylinders, mesh render assets with proxy geometry, and arbitrary non-dynamic support parts when `--include-static-parts` is used.
- `build_asset_physics_spec.py`: create mesh-render/proxy-collision object specs from HUMOTO/Objaverse/3D-FRONT GLBs, including HUMOTO weight-to-mass metadata when available.
- `physics_scene.blend`: Blender scene template.

## Output Used By Training

The default training config reads:

```text
/data/mseizde/com4d/COM4D/dataset_json/physics.json
```

## Articraft visual URDF pilot

`generate_articraft_metadata.py` converts one extracted Articraft `model.urdf` into
per-link GLB meshes and a fixed-base, joint-driven trajectory. It drives one
revolute, continuous, or prismatic joint through a smooth out-and-back motion;
other joints stay at zero. This is prescribed kinematics, not contact physics.
The converter rejects missing meshes, unsupported visuals, broken link trees,
and unusable joint limits. Review the generated sequence before training.

```bash
cd /data/mseizde/com4d/COM4D
micromamba run -n com4d python datasets/synthetic/physics/generate_articraft_metadata.py \
  --urdf <extracted-articraft-asset>/model.urdf \
  --output outputs/articraft_raw/<sequence-name> --frames 32
micromamba run -n com4d blender --background \
  --python datasets/synthetic/physics/render_physics_outputs.py -- \
  --base-dir outputs/articraft_raw/<sequence-name> --device CPU \
  --write-amodal-masks --save-depth --save-normals
micromamba run -n com4d python datasets/synthetic/physics/preprocess_physics_outputs.py \
  --input-root outputs/articraft_raw \
  --output-root datasets/processed/articraft \
  --json-output dataset_json/articraft.json \
  --include-parts --require-masks --num-points 8192
```

### Robot-arm appearance check

For a more informative first look, use the three-archive
`articraft_robot_arm_pilot.txt` shortlist. These assets have shoulder joints;
the first also contains explicit gray, orange, and dark URDF colors. The
converter now stores URDF visual colors in the GLBs, while colorless links get
distinct muted fallback colors. Motion starts at the neutral or closed joint position
and stays within the joint limits.

```bash
micromamba run -n com4d python datasets/synthetic/physics/run_articraft_pilot.py \
  --shortlist datasets/synthetic/physics/articraft_robot_arm_pilot.txt \
  --joint shoulder_pitch --stage all --frames 24 \
  --resolution 512 --samples 16 \
  --work-root outputs/articraft_robot_arm_pilot
```

Inspect `raw/<asset>/render_rgb/` and the visible and amodal masks at full
resolution. To compare another camera angle, use a new `--work-root` and add
`--camera-azimuth 45`. The renderer corrects the axis rotation introduced
when Blender imports the converted GLBs; without it, RGB and masks are
misaligned with the URDF poses and `points.npy`. Rebuild any Articraft output
made before this correction using `--force --stage all`. Check remaining link
gaps visually and reject assets whose source geometry is invalid.

### Run the downloaded 80-asset shortlist

The downloaded repository already contains `pilot_files.txt` with 80 archives
covering hinged, prismatic, rotary, and compound mechanisms. The pilot runner
reads that list, extracts only those archives, converts each URDF, and records
per-asset failures in `pilot_report.json`. It resumes completed sequences.

First test three assets at low resolution in a separate output directory:

```bash
cd /data/mseizde/com4d/COM4D
micromamba run -n com4d python datasets/synthetic/physics/run_articraft_pilot.py \
  --stage all --limit 3 --frames 4 --resolution 128 --samples 2 \
  --work-root outputs/articraft_smoke
```

Inspect the RGB frames, visible masks, amodal masks, and `pilot_report.json`.
Then prepare all 80 and run the full pilot. Preparation is much cheaper than
rendering and can reveal URDF issues first:

```bash
micromamba run -n com4d python datasets/synthetic/physics/run_articraft_pilot.py \
  --stage prepare --work-root outputs/articraft_pilot

micromamba run -n com4d python datasets/synthetic/physics/run_articraft_pilot.py \
  --stage all --work-root outputs/articraft_pilot \
  --json-output dataset_json/articraft.json \
  --processed-root datasets/processed/articraft \
  --frames 32 --resolution 512 --samples 16 \
  --num-points 8192 --preprocess-workers 4
```

The full command writes `dataset_json/articraft.json` containing only
successfully rendered sequences. A nonzero exit code means at least one asset
failed; check `outputs/articraft_pilot/pilot_report.json` and per-asset Blender
logs in `outputs/articraft_pilot/logs/`. Run `--stage render` to retry failed
renders, then `--stage preprocess` to rebuild the JSON from successful renders.
Depth and normal passes are optional and are not generated by this pilot
runner. Review mask occupancy and image framing before using the JSON for
training. Keep sibling asset variants in the same train or evaluation split.

Use `configs/sdemb/mf8_mp8_nt512_articraft.yaml` for a dedicated Articraft
experiment. It references `dataset_json/articraft.json` and enables physics
sampling at 0.2. The normal training config is unchanged. The processed
manifest and `num_parts.json` retain stable part names plus parent object,
URDF link, parent link, joint identity, and per-frame joint position. Existing
`points.npy` files contain complete posed mesh surface samples; depth files
from the renderer are separate camera-visible ground truth.


### Experimental all-frame rigid canonical fusion

The preprocessor now labels each tracked physics part as `static` or
`dynamic-rigid` by checking its pose over the complete trajectory. It also
writes one `*_canonical_parts.npy` file per sequence: every link is sampled
once in link-local coordinates, and that exact target is shared by all frames.
Non-physics datasets without these fields continue through the existing
`dynamic-deformable` path.

`configs/sdemb/mf8_mp8_nt512_articraft_canonical_fusion.yaml` enables an
optional training branch. For each static or dynamic-rigid link, it packs all
sampled masked-frame DINO tokens into one cross-attention context and denoises
one canonical latent bank. The usual frame-by-part COM4D objective remains
active. The same config enables the existing per-frame SE(3) pose head, with
pose loss masked to rigid/static entries. The standard Articraft config leaves
all of this disabled.

Regenerate an existing pilot so its manifest contains canonical targets and
motion labels:

```bash
micromamba run -n com4d python \
  datasets/synthetic/physics/run_articraft_pilot.py \
  --stage preprocess --force --work-root outputs/articraft_smoke \
  --limit 3 --frames 4 --num-points 8192
```

For a quick capacity check, overfit the three-sequence smoke set for about 300
updates. The 16-token batch fits the four-frame/four-link pump and pairs the two
eight-token objects:

```bash
CUDA_VISIBLE_DEVICES=0 micromamba run -n com4d accelerate launch \
  --num_processes 1 src/train_com4d.py \
  --config configs/sdemb/mf8_mp8_nt512_articraft_canonical_fusion.yaml \
  --tag articraft_canonical_smoke_overfit \
  --output_dir outputs/training \
  --max_train_steps 300 --max_val_steps 0 --offline_wandb \
  dataset_physics.config=[/data/mseizde/com4d/COM4D/outputs/articraft_smoke/articraft.json] \
  dataset_physics.training_ratio=1.0 \
  dataset_physics.min_num_frames=4 dataset_physics.max_num_frames=4 \
  train.physics_data_prob=1.0 train.batch_size_per_gpu=16 \
  train.early_eval_freq=100000 train.eval_freq=100000 \
  train.save_freq=100
```

Compare this against the standard Articraft config with the same overrides and
seed. Watch `loss_rigid_canonical`, rigid pose translation/rotation losses, and the
ordinary validation reconstruction metrics. A useful first result is rapid
reduction of the canonical objective plus stable pose losses and better standard
per-frame validation geometry. This branch adds a second
transformer forward on physics steps, so expect higher memory use and lower
throughput. Full canonical-mesh-plus-pose export is a later inference change;
this experiment first tests whether all-frame evidence improves the learned
canonical geometry.
