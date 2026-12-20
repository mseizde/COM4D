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

The thesis dataset uses simulated rigid-body interactions and Kubric/GSO assets.
The generators and preprocessing stages above provide the data pipeline; the
training mixture and retained frame counts are documented in
`docs/thesis_reproduction.md` and the thesis appendix. HUMOTO is prepared
separately using the scripts listed in `datasets/README_preprocess.md`.
