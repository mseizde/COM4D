# Dataset Preprocessing

COM4D training data should use a right-handed **+Y-up** stored coordinate
system. A coordinate conversion does not semantically orient arbitrary imported
assets: Objaverse and GSO objects still need review if canonical pose matters.

Preprocessors are grouped by dataset under `preprocess/3dfront/`,
`preprocess/deformingthings/`, `preprocess/humoto/`, and
`preprocess/objaverse/`. Shared mesh sampling, fixed-camera rendering, and FBX
conversion helpers remain directly under `preprocess/`.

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
python datasets/preprocess/3dfront/3dfront_json.py \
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

bash datasets/preprocess/run_fbx_range.sh datasets/preprocess/deformingthings/fbx_jobs.txt \
    <humanoids-out-dir> \
    <blender-executable-path> \
    0 199 \
    --start-frame 1 --end-frame 64
```

#### Animals
Extract per-frame meshes using:

```sh
python datasets/preprocess/deformingthings/anime_to_glb.py \
  --input DeformingThings4D/animals \
  --output <animals-out-dir> \
  --max-frames 64 \
  --workers 1
```


### Re-Scale & Center & Orient
GLBs from `.anime` files have wrong orientation. Thus we re-orient them using the following script. We do this only for the animals.
```sh
python datasets/preprocess/deformingthings/reorient_glbs.py \
    --input <animals-out-dir> \
    --workers 8
```

Lastly, we scale the meshes and apply a global translation so that the center of the animation is at the center of the scene. We do this for both animals and humans.
```sh
python datasets/preprocess/deformingthings/center_and_scale_glb_sequence.py \
    <animals-out-dir> \
    <animals-scaled-out-dir> \
    --frame-limit 32 --num-samples 1000 --seed 42

python datasets/preprocess/deformingthings/center_and_scale_glb_sequence.py \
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
python datasets/preprocess/deformingthings/deformingthings_json.py \
        --pair <animals-scaled-preprocessed-out-dir>:<animals-scaled-render-out-dir> \
        --pair <humanoids-scaled-preprocessed-out-dir>:<humanoids-scaled-render-out-dir> \
        -o ./dataset_json/deformingthings.json --pretty
```

To weight humanoids and animals independently during 4D training, split the
global training set by category. Keeping the original ordered 90/10 split
prevents category-specific source loaders from accidentally pulling validation
sequences into training:

```sh
python datasets/preprocess/deformingthings/split_deformingthings_manifest.py \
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
    'train.dataset_4d_jsons=[dataset_json/deformingthings_humanoids_train.json,dataset_json/deformingthings_animals_train.json]' \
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
python datasets/preprocess/objaverse/center_and_scale_glb_folder.py \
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
python datasets/preprocess/objaverse/objaverse_json.py \
  --preprocessed-root <objaverse-scaled-preprocessed-out-dir> \
  --render-root <objaverse-scaled-render-out-dir> \
  --glb-root <objaverse-scaled-out-dir> \
  --output ./dataset_json/objaverse.json
```

## HUMOTO

Extract per-frame GLBs using the supplied FBX list, then render and sample the
same GLBs. Split the job-index range across machines if needed:

```sh
bash datasets/preprocess/run_fbx_range.sh \
  <humoto-fbx-list> \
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
python datasets/preprocess/humoto/humoto_json.py \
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
python datasets/preprocess/humoto/render_humoto_visible_masks.py \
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
python datasets/preprocess/humoto/audit_humoto_part_motion.py \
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

Use the thesis launcher as the supported entry point for the five interaction
collections (four procedural sets and Kubric/GSO):

```sh
bash sh/preprocess_synthetic_physics.sh
```

It generates raw simulations and renders, preprocesses point clouds and
manifests, copies masks, and filters border-touching dynamic frames. Defaults
are 100 ball, 75 cuboid, 100 support, 100 partial-visibility, and 300 Kubric/GSO
sequences. Set `RUN_PROCEDURAL=0` or `RUN_GSO=0` to select a family. The
launcher documents its supported overrides at the top of
[`sh/preprocess_synthetic_physics.sh`](../sh/preprocess_synthetic_physics.sh);
notably, `PHYSICS_DATA_ROOT`, `PHYSICS_JSON_ROOT`, `BLENDER_BIN`,
`KUBRIC_ROOT`, worker counts, render settings, per-collection counts, and
scenario lists are configurable. Existing procedural outputs are reused by
default; set `SKIP_EXISTING=0` to regenerate them. The launcher does not delete
old output directories.

The launcher writes raw data, processed samples, and manifests under the
configured roots. Its final message notes that the simulator uses +Z-up. The
launcher does not create the `_yup.json` manifests consumed by
`sh/train_thesis_variant.sh`, and does not perform the required +Z-up to +Y-up
coordinate migration. Do not pass its manifests directly to training: geometry,
normals, poses, velocities, and camera/world vectors must all be transformed
consistently (RGB images and masks do not change). The migration utility used
for the reported thesis manifests is not included in this release. This is the
one necessary qualification beyond the launcher command; the README cannot
claim that running the launcher alone reproduces the final training-ready
physics manifests.

For implementation details or to run one stage manually, see the Python
entry points under `datasets/synthetic/physics/`. Their roles are visible in
the launcher: procedural generation, Kubric/GSO generation, preprocessing, and
border-frame filtering. The example commands formerly listed here duplicated
the launcher with machine-specific paths and described intermediate manifests
that are not the final thesis training inputs, so they have been removed.


## Final
If you have done all the steps correctly and without errors, you should have the following structure:
```
dataset_json/
├── 3dfront.json            # Static multi-object indoor scenes
├── deformingthings.json    # Single-object temporal deformations
├── humoto.json             # Human-object temporal interactions
├── objaverse.json          # Static object-centric assets
└── <physics-source>_yup.json
```

If you encounter any issues, feel free to open an issue.
