# Dataset Preprocessing

COM4D training data should use a right-handed **+Y-up** stored coordinate
system. A coordinate conversion does not semantically orient arbitrary imported
assets: Objaverse and GSO objects still need review if canonical pose matters.

## 3D-FRONT

### Rendering
This dataset comes with pre-rendered GLBs. Test set comes from [MIDI-3D](https://huggingface.co/datasets/huanngzh/3D-Front).

### Point Sampling
```sh
python datasets/preprocess/mesh_to_point.py \
    --input <path-to-3d-front-scene-root> \
    --output <path-to-3d-front-scene-preprocessed-root> \
    --normalize 1 \
    --workers 1
```

### JSON
```sh
python datasets/preprocess/3dfront_json.py \
    --input <path-to-3d-front-scene-preprocessed-root> \
    --render-root <path-to-3d-front-render-root> \
    --glb-root <path-to-3d-front-scene-root> \
    --output ./dataset_json/3dfront.json
```

## DeformingThings4D
`/animals` has only `.anime` files whereas `/humanoids` has both `.anime` and `.fbx` files. We'll process them accordingly.

### Per-frame Mesh Extraction

#### Humanoids
You'll need [BlenderPY](https://docs.blender.org/api/current/info_quickstart.html) installed on your system for this step.

Run the following command to make sure everything works:
```sh
blender -b --python datasets/preprocess/fbx_to_glb.py -- \
    --fbx DeformingThings4D/humanoids/AJ_BigStomachHit/AJ_BigStomachHit.fbx \
    --output-dir ./test_fbx \
    --end-frame 4
```

For processing all humanoids (do not forget to update the paths in .txt file):
```sh
mkdir -p <humanoids-out-dir>

bash datasets/preprocess/run_fbx_range.sh datasets/preprocess/fbx_jobs.txt \
    <humanoids-out-dir> \
    <blender-executable-path> \
    0 199 \
    --start-frame 1 --end-frame 64
```

#### Animals
Extract per-frame meshes using:

```sh
python datasets/preprocess/anime_to_glb.py \
  --input DeformingThings4D/animals \
  --output <animals-out-dir> \
  --max-frames 64 \
  --workers 1
```


### Re-Scale & Center & Orient
GLBs from `.anime` files have wrong orientation. Thus we re-orient them using the following script. We do this only for the animals.
```sh
python datasets/preprocess/reorient_glbs.py \
    --input <animals-out-dir> \
    --workers 8
```

Lastly, we scale the meshes and apply a global translation so that the center of the animation is at the center of the scene. We do this for both animals and humans.
```sh
python datasets/preprocess/center_and_scale_glb_sequence.py \
    <animals-out-dir> \
    <animals-scaled-out-dir> \
    --frame-limit 32 --num-samples 1000 --seed 42

python datasets/preprocess/center_and_scale_glb_sequence.py \
    <humanoids-out-dir> \
    <humanoids-scaled-out-dir> \
    --frame-limit 32 --num-samples 1000 --seed 42
```

### Point Sampling
```sh
python datasets/preprocess/mesh_to_point.py \
    --input <animals-scaled-out-dir> \
    --output <animals-scaled-preprocessed-out-dir> \
    --normalize 0 \
    --workers 1

python datasets/preprocess/mesh_to_point.py \
    --input <humanoids-scaled-out-dir> \
    --output <humanoids-scaled-preprocessed-out-dir> \
    --normalize 0 \
    --workers 1
```

### Rendering
```sh
python datasets/preprocess/render_fixed_cam.py \
    --input <animals-scaled-out-dir> \
    --output <animals-scaled-render-out-dir> \
    --workers 4 \
    --auto-exposure \
    --use-palette-color

python datasets/preprocess/render_fixed_cam.py \
    --input <humanoids-scaled-out-dir> \
    --output <humanoids-scaled-render-out-dir> \
    --workers 4 \
    --auto-exposure
```

### JSON
```sh
python datasets/preprocess/deformingthings_json.py \
        --pair <animals-scaled-preprocessed-out-dir>:<animals-scaled-render-out-dir> \
        --pair <humanoids-scaled-preprocessed-out-dir>:<humanoids-scaled-render-out-dir> \
        -o ./dataset_json/deformingthings.json --pretty
```

To weight humanoids and animals independently during 4D training, split the
global training set by category. Keeping the original ordered 90/10 split
prevents category-specific source loaders from accidentally pulling validation
sequences into training:

```sh
python datasets/preprocess/split_deformingthings_manifest.py \
    --input dataset_json/deformingthings.json \
    --humanoids-output dataset_json/deformingthings_humanoids_train.json \
    --animals-output dataset_json/deformingthings_animals_train.json \
    --training-only --training-ratio 0.9 \
    --pretty
```

The trainer accepts matching source, conditional-probability, and source
training-ratio lists. For an equal humanoid / animal split within the 4D stream:

```sh
bash sh/train.sh 4 \
    'train.dataset_4d_jsons=[/data/mseizde/com4d/COM4D/dataset_json/deformingthings_humanoids_train.json,/data/mseizde/com4d/COM4D/dataset_json/deformingthings_animals_train.json]' \
    'train.dataset_4d_probs=[0.5,0.5]' \
    'train.dataset_4d_training_ratios=[1.0,1.0]'
```

`train.dataset_4d_probs` is normalized and controls only which source supplies
a step after the outer training mixture has selected 4D data.
`train.dataset_4d_training_ratios` controls the ordered split inside each source;
set it to `1.0` for manifests already restricted to global training IDs. The
validation loader continues to use the original combined manifest and its
original validation split. Existing configs that omit these options retain the
original combined-manifest behavior.

## Objaverse

Recommended raw GLB layout before scaling:
```text
<objaverse-dir>/
├── <obj_uid>/
│   └── mesh.glb
├── <obj_uid>/
│   └── mesh.glb
└── ...
```

If your downloads are still in the default Objaverse cache layout
`hf-objaverse-v1/glbs/<shard>/<uid>.glb`, first restructure them with:
```sh
python datasets/preprocess/objaverse/restructure_objaverse_glbs.py \
    --input-root <download-dir>/hf-objaverse-v1/glbs \
    --output-root <objaverse-dir> \
    --mode symlink
```

### Scale
```sh
python datasets/preprocess/center_and_scale_glb_folder.py \
    --input <objaverse-dir> \
    --output <objaverse-scaled-out-dir> \
    --workers 4
```

### Point Sampling
```sh
python datasets/preprocess/mesh_to_point.py \
    --input <objaverse-scaled-out-dir> \
    --output <objaverse-scaled-preprocessed-out-dir> \
    --normalize 0 \
    --workers 1
```

### Rendering
```sh
python datasets/preprocess/render_fixed_cam.py \
    --input <objaverse-scaled-out-dir> \
    --output <objaverse-scaled-render-out-dir> \
    --workers 4 \
    --auto-exposure
```

### JSON
```sh
python datasets/preprocess/objaverse_json.py \
  --preprocessed-root <objaverse-scaled-preprocessed-out-dir> \
  --render-root <objaverse-scaled-render-out-dir> \
  --glb-root <objaverse-scaled-out-dir> \
  --output ./dataset_json/objaverse.json
```

### Canonical Multi-view Training

Render an ordered orbit from the same scaled GLBs used for point sampling, then
write the frame-sequence manifest consumed by the physics/canonical loader:

```sh
python datasets/preprocess/render_multiview_orbit.py \
  --input <objaverse-scaled-out-dir> \
  --output <objaverse-multiview-render-dir> \
  --num-views 16 --workers 4 --auto-exposure

python datasets/preprocess/objaverse_json.py \
  --preprocessed-root <objaverse-scaled-preprocessed-out-dir> \
  --render-root <objaverse-multiview-render-dir> \
  --glb-root <objaverse-scaled-out-dir> \
  --image-glob 'render_*.png' \
  --canonical-multiview \
  --output ./dataset_json/objaverse_multiview_canonical.json
```

Use `--object-ids-file <accepted-ids.txt>` while rendering to restrict the data
to reviewed, semantically upright assets. If an asset needs rotation, apply the
same stored transform to its GLB, sampled points, and renders before including
it; rotating only one representation creates inconsistent supervision.

## HUMOTO

Extract per-frame GLBs using the supplied FBX list, then render and sample the
same GLBs. Split the job-index range across machines if needed:

```sh
bash datasets/preprocess/run_fbx_range.sh \
  datasets/preprocess/humoto_fbx_jobs.txt \
  <humoto-glb-root> <blender-executable> <first-job> <last-job> \
  --start-frame 1 --end-frame 64

python datasets/preprocess/render_fixed_cam.py \
  --input <humoto-glb-root> \
  --output <humoto-render-root> \
  --workers 4 --auto-exposure

python datasets/preprocess/mesh_to_point.py \
  --input <humoto-glb-root> \
  --output <humoto-points-root> \
  --normalize 0 --workers 4 \
  --part-mode humoto_actor_scene
```

`humoto_actor_scene` saves stable actor and non-actor parts. Use the default
`raw` mode instead when this split is not wanted. Finally pair the frames with
the original action YAML metadata:

```sh
python datasets/preprocess/humoto_json.py \
  --preprocessed-root <humoto-points-root> \
  --render-root <humoto-render-root> \
  --yaml-root <humoto-yaml-root> \
  --output ./dataset_json/humoto.json \
  --strict --pretty
```

HUMOTO currently has no explicit coordinate-convention field in its manifest.
Verify the extracted GLBs are +Y-up before mixing a newly processed copy with
the datasets below.

To export occlusion-aware, per-part visible masks from the same fixed camera
used by `render_fixed_cam.py`, run:

```sh
python datasets/preprocess/render_humoto_visible_masks.py \
  --input <humoto-glb-root> \
  --output <humoto-output-root>
```

The output is `<humoto-output-root>/masks_visible/<sample>/<part>/frame_XXXX.png`.
Each non-actor GLB geometry is a separate part, while all actor geometry
(including eyes) is grouped under `human`. The script uses the group-level
camera fit from `render_fixed_cam.py`, computes full-scene depth, and retains
only pixels where each part is visible. Existing masks are skipped; pass
`--overwrite` to regenerate them. The default depth tolerance is `1e-4` scene
units and can be adjusted with `--depth-tolerance`.

To audit which parts move across a sequence and save a JSON classification:

```sh
python datasets/preprocess/audit_humoto_part_motion.py \
  --input <humoto-glb-root> \
  --output <humoto-output-root>/part_motion_audit.json \
  --motion-threshold-m 0.01
```

This compares world-space geometry across the baked-frame GLBs. The human,
including eyes, is always labeled dynamic. Other parts are dynamic if their
centroid or mean corresponding-vertex displacement reaches the threshold;
the report includes these measurements so classifications can be reviewed.
The threshold is a heuristic for this sequence, not an authored HUMOTO label.


## Synthetic Physics

The physics pipeline is separate from the static/asset datasets above. It creates PyBullet trajectories, renders RGB/masks/meshes/transforms in Blender, then converts the raw sequence folders into COM4D `points.npy` and manifest JSON entries.

### Generate Raw Sequences

Use `datasets/synthetic/physics/generate_physics_dataset.py` for training datasets. It cycles scenario names, randomizes dynamics/camera/materials, runs `run_physics_pipeline.py` for each sample, then calls `preprocess_physics_outputs.py`.

```sh
cd /data/mseizde/com4d/COM4D

micromamba run -n com4d python datasets/synthetic/physics/generate_physics_dataset.py \
  --num-samples 75 \
  --scenarios cuboid_drop,cuboid_tip,cube_slide \
  --num-frames 48 \
  --workers 4 \
  --preprocess-workers 4 \
  --raw-root /mnt/mocap_b/work/com4d/datasets/processed/physics/raw_cuboids_75 \
  --processed-root /mnt/mocap_b/work/com4d/datasets/processed/physics/processed_cuboids_75_seqnorm_static \
  --json-output /data/mseizde/com4d/COM4D/dataset_json/physics_cuboids_75_seqnorm_static.json \
  --blender-bin /data/mseizde/com4d/tools/blender-3.6.5-linux-x64/blender \
  --device CPU \
  --resolution 512 \
  --samples 64 \
  --num-points 32768 \
  --looks red,blue,green,orange \
  --floor-looks gray,light_gray,blue_gray \
  --light-energy-range 320 520 \
  --light-size-range 4 7 \
  --include-static-parts \
  --write-masks \
  --overwrite \
  --keep-raw
```

Use `--write-masks` for datasets that may train object-memory or visibility paths. If older raw data was rendered with `--skip-masks`, rerender masks only:

```sh
micromamba run -n com4d python datasets/synthetic/physics/rerender_physics_masks.py \
  --raw-root /mnt/mocap_b/work/com4d/datasets/processed/physics/raw_cuboids_75 \
  --workers 4
```

### Normalize And Build The Manifest

For DeformingThings-style sequence normalization, rerun preprocessing from raw data with one shared transform per sequence. Do not use per-frame `--normalize-surfaces` for physics training.

```sh
micromamba run -n com4d python datasets/synthetic/physics/preprocess_physics_outputs.py \
  --input-root /mnt/mocap_b/work/com4d/datasets/processed/physics/raw_cuboids_75 \
  --output-root /mnt/mocap_b/work/com4d/datasets/processed/physics/processed_cuboids_75_seqnorm_static \
  --json-output /data/mseizde/com4d/COM4D/dataset_json/physics_cuboids_75_seqnorm_static_masks.json \
  --num-points 32768 \
  --sphere-subdivisions 4 \
  --workers 4 \
  --include-parts \
  --include-static-parts \
  --sequence-normalize-surfaces \
  --copy-masks \
  --require-masks
```

This writes normalized frame GLBs, `points.npy`, copied RGB frames, mask paths, visibility fields, object poses, and a training manifest. The generated cuboid objects are named `rigid_0`. With `--include-static-parts`, all non-dynamic render objects are included after dynamic parts, so support names such as `table`, `ramp`, `wall`, `occluder_box`, and `floor` can be supervised when present in metadata.

### Physics Coordinate Convention

The physics simulator stores geometry and motion as +Z-up. The thesis training
manifests use +Y-up. The coordinate-migration utility used to materialize those
training manifests is not included in this release, so the raw output from the
launcher below must not be passed directly to training without applying the
same +Z-up to +Y-up transform to geometry, normals, poses, velocities, and
camera/world vectors. RGB images and masks do not need a pixel-space change.
The GSO basis conversion also does not correct assets whose canonical mesh was
already semantically misoriented.

### Complete Synthetic Physics Training Data

The thesis training mixture uses four procedural interaction collections and
one Kubric/GSO collection. Run the shared launcher to generate and preprocess
all five collections, including sequence normalization, object parts, RGB and
mask copying, and border-frame filtering:

```sh
bash sh/preprocess_synthetic_physics.sh
```

Set `RUN_PROCEDURAL=0` or `RUN_GSO=0` to run one family only. The default
counts are 100 ball interactions, 75 cuboid interactions, 100 support
interactions, 100 partial-visibility interactions, and 300 Kubric/GSO
sequences. `PHYSICS_DATA_ROOT`, `PHYSICS_JSON_ROOT`, `BLENDER_BIN`,
`KUBRIC_ROOT`, `PROCEDURAL_WORKERS`, `PREPROCESS_WORKERS`, `RESOLUTION`, and
`BLENDER_SAMPLES` control locations and runtime settings. Collection-specific
counts and scenario lists can be overridden with `BALL_SAMPLES`,
`BALL_SCENARIOS`, `CUBOID_SAMPLES`, `CUBOID_SCENARIOS`, `SUPPORT_SAMPLES`,
`SUPPORT_SCENARIOS`, `OCCLUDED_SAMPLES`, and `OCCLUDED_SCENARIOS`.

The launcher resumes existing procedural outputs by default; set
`SKIP_EXISTING=0` to regenerate them. It does not delete previous data. The
Kubric/GSO branch uses the focused camera and asset filtering configuration
used by the thesis data collection. These simulators store physics coordinates
as +Z-up; convert the manifests and geometry to the training +Y-up convention
before using them for training. The coordinate-conversion limitation is described above.

Audit only the GSO assets actually referenced by a processed training root:

```sh
python scripts/render_gso_canonical_audit.py \
  --processed-root /mnt/mocap_b/work/com4d/datasets/processed/physics/processed_kubric_gso_300_v2_focused \
  --output-root /mnt/mocap_b/work/com4d/datasets/processed/physics/gso_canonical_audit
```

This writes six-view, axis-labelled contact sheets and an editable
`gso_canonical_orientation_decisions.json`. Reruns preserve existing decisions
and skip existing sheets. After editing, validate the file with the same command
plus `--validate-only`.

Preview the reviewed rotations in a separate directory before changing training
targets:

```sh
python scripts/render_gso_canonical_audit.py \
  --processed-root /mnt/mocap_b/work/com4d/datasets/processed/physics/processed_kubric_gso_300_v2_focused \
  --output-root /mnt/mocap_b/work/com4d/datasets/processed/physics/gso_canonical_audit_corrected \
  --decisions /mnt/mocap_b/work/com4d/datasets/processed/physics/gso_canonical_audit/gso_canonical_orientation_decisions.json \
  --apply-decisions --tile-size 256
```

After accepting the previews, materialize corrected canonical surfaces and
inverse-adjusted object-to-world rotations. World-frame surfaces, RGB, masks,
cameras, translations, and world velocities are reused unchanged:

```sh
python scripts/apply_gso_canonical_orientations.py \
  --input-manifest dataset_json/physics_kubric_gso_300_v2_focused_masks_clean_rigid_yup.json \
  --decisions /mnt/mocap_b/work/com4d/datasets/processed/physics/gso_canonical_audit/gso_canonical_orientation_decisions.json \
  --output-manifest dataset_json/physics_kubric_gso_300_v2_focused_masks_clean_rigid_yup_semantic.json \
  --output-root /mnt/mocap_b/work/com4d/datasets/processed/physics/processed_kubric_gso_300_v2_focused_yup_semantic
```

### Filter Bad Frames

Filter border-touching dynamic objects after preprocessing. The cleaner defaults to `ball_`, so pass `--object-prefix rigid_` for cuboids.

```sh
cp dataset_json/physics_cuboids_75_seqnorm_static_masks.json \
   dataset_json/physics_cuboids_75_seqnorm_static_masks_clean.json

python datasets/synthetic/physics/clean_border_frames.py \
  --manifest dataset_json/physics_cuboids_75_seqnorm_static_masks_clean.json \
  --object-prefix rigid_ \
  --apply \
  --report dataset_json/physics_cuboids_75_seqnorm_static_masks_clean_rigid_report.json \
  --backup-dir /data/mseizde/com4d/outputs/data_cleanup
```

### Training Mix

Add physics manifests as separate sources instead of merging every sequence into one JSON. This keeps ablations clear and lets each source use its own object filter.

```sh
train.physics_dataset_jsons='[/data/mseizde/com4d/COM4D/dataset_json/physics_train_100_static_seqnorm_32768_clean.json,/data/mseizde/com4d/COM4D/dataset_json/physics_cuboids_75_seqnorm_static_masks_clean.json,/data/mseizde/com4d/COM4D/dataset_json/humoto.json]' \
train.physics_dataset_probs='[0.2,0.6,0.2]' \
train.physics_dataset_spatiotemporal_grid='[true,true,true]' \
train.physics_dataset_min_num_frames='[null,null,4]' \
train.physics_dataset_max_num_frames='[null,null,4]' \
train.physics_dataset_surface_num_points='[32768,32768,204800]' \
train.physics_dataset_include_object_name_prefixes='[[ball_],[rigid_],[]]'
```

Use the `_yup.json` physics manifests in actual training commands. Canonical
Objaverse multi-view data can be added as another source with
`physics_dataset_num_spatial_parts=1` and object-mask conditioning disabled.

Use `[[rigid_]]` to train only the moving cuboid. Use `[]` for the cuboid source when you intentionally want static support geometry in the spatio-temporal grid too; then check `max_num_spatial_parts` and `max_num_parts`.

### Evaluation Datasets

For raw synthetic evaluation, use `run_physics_pipeline.py`, not the training generator, because reconstruction metrics need `gt_raw/<sample>/meshes/` and `gt_raw/<sample>/transforms/`.

```sh
EVAL_DATASET=/mnt/mocap_b/work/com4d/datasets/synthetic/physics_compare_cuboids
BLENDER=/data/mseizde/com4d/tools/blender-3.6.5-linux-x64/blender

micromamba run -n com4d python datasets/synthetic/physics/run_physics_pipeline.py \
  --output-dir "$EVAL_DATASET/gt_raw/cuboid_drop_000000" \
  --scenario cuboid_drop --num-frames 48 --seed 10000 \
  --rigid-size 0.36 0.24 0.72 --rigid-mass 1.1 \
  --rigid-position 0.05 0.02 1.35 --rigid-quaternion 0 0 0 1 \
  --rigid-velocity 0.35 0.04 0 --rigid-angular-velocity 1.1 -0.8 0.5 \
  --restitution 0.45 --lateral-friction 0.45 \
  --random-view --view-seed 10000 --camera-target 0 0 0.75 \
  --camera-distance 3.2 --camera-height 1.0 --camera-azimuth 25 --camera-focal-length 36 \
  --blender-bin "$BLENDER" --device CPU --resolution 512 --samples 64
```

Then prepare inference input with `scripts/eval/physics/prepare_physics_inference_input.py` and run `scripts/eval/physics/run_physics_statistical_eval.py`. Use `--render-animations --force-diagnostic-gifs` to write `animation.gif`, `animation_diagnostic.gif`, and `animation_gt_overlay.gif` under `outputs/evaluation/.../predictions`.

### Adding Interaction And Support Scenarios

The simulator, renderer, and preprocessor now understand generalized `objects` entries for spheres, boxes/cuboids, cylinders, planes, per-object poses, velocities, and rendered object names. Scenario defaults are still Python dictionaries in `datasets/synthetic/physics/simulate_physics_scenario.py`, but `run_physics_pipeline.py --scenario-config <json>` can override those defaults for one-off declarative tests.

Recommended spec shape:

```json
{
  "scenario": "table_edge_fall",
  "objects": {
    "rigid_0": {"type": "box", "dynamic": true, "size": [0.32, 0.24, 0.55], "mass": 1.0},
    "table": {"type": "box", "dynamic": false, "size": [1.8, 1.0, 0.12]},
    "floor": {"type": "plane", "dynamic": false}
  },
  "initial_state": {
    "rigid_0": {"position": [0.72, 0.0, 0.72], "quaternion_xyzw": [0, 0, 0, 1], "velocity": [0.6, 0, 0]},
    "table": {"position": [0, 0, 0.5], "quaternion_xyzw": [0, 0, 0, 1]}
  },
  "contacts_expected": [["rigid_0", "table"], ["rigid_0", "floor"]],
  "render_objects": ["rigid_0", "table", "floor"],
  "supervised_prefixes": ["rigid_"]
}
```

For larger curricula, add generators that sample these object specs rather than adding one-off branches for every case. Keep static supports visible in RGB first, and only include them as supervised parts when the training config has enough part budget.

Implemented starter scenario labels: `table_edge_fall`, `stacked_cuboids`, `rigid_push`, and `cylinder_ramp`. Good scenario families to extend next:

- Support: `table_edge_fall`, `object_slides_off_table`, `support_removal`.
- Stacking: `stacked_cuboids_collapse`, `domino_pair`, `top_object_pushed`.
- Ramps: `cube_slide_on_ramp`, `cylinder_roll_on_ramp`, `object_hits_ramp_wall`.
- Cross-object pushes: `sphere_cuboid_collision`, `cuboid_cuboid_push`, `kinematic_pusher_hits_object`.
- Occluded interactions: add `occluder_box` to each validated scenario after masks and visibility are reliable.

Cylinder support is wired through PyBullet, Blender rendering, and preprocessing. Mesh assets from Objaverse/3D-FRONT/HUMOTO can be recorded with `type: "mesh"`, `mesh_path`, `mesh_scale`, and a simple collision proxy such as `collision_type: "box"` plus `collision_size`; use convex/VHACD proxies later when stability matters more than speed.


Generate a mesh-render/proxy-collision object spec from a HUMOTO object with:

```sh
micromamba run -n com4d python datasets/synthetic/physics/build_asset_physics_spec.py \
  --mesh /mnt/mocap_b/work/com4d/datasets/raw/HUMOTO/humoto_objects_0805/can/can.glb \
  --yaml /mnt/mocap_b/work/com4d/datasets/raw/HUMOTO/humoto_objects_0805/can/can.yaml \
  --name asset_can \
  --position 0 0 0.5 \
  --output /tmp/asset_can_spec.json
```

The helper records `asset_metadata` with bounding-box volume, optional watertight mesh volume, density estimate, and a uniform-box inertia diagonal. It treats HUMOTO `weight` values greater than 20 as grams and smaller values as kg unless `--weight-unit` is set explicitly. Paste or merge the emitted object entry into a `--scenario-config` JSON.

## Final
If you have done all the steps correctly and without errors, you should have the following structure:
```
dataset_json/
├── 3dfront.json            # Static multi-object indoor scenes
├── deformingthings.json    # Single-object temporal deformations
├── humoto.json             # Human-object temporal interactions
├── objaverse.json          # Static object-centric assets
├── objaverse_multiview_canonical.json
└── <physics-source>_yup.json
```

If you encounter any issues, feel free to open an issue.
