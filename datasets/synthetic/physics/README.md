# Synthetic Physics Dataset

Generate the thesis interaction data with one command from the repository root:

```sh
bash sh/preprocess_synthetic_physics.sh
```

The launcher builds four procedural collections and one Kubric/GSO collection.
It invokes the collection generators, preprocessing, and border-frame filtering;
see the launcher for defaults and environment overrides. It reuses completed
outputs by default.

The dataset code is split along actual runtime boundaries:

- `generate_physics_dataset.py` generates and preprocesses procedural samples.
- `generate_kubric_gso_physics_dataset.py` builds the Kubric/GSO collection.
- `run_physics_pipeline.py` runs one sample through metadata generation and
  Blender rendering; evaluation uses this single-sample entry point.
- `generate_physics_metadata.py`, `simulate_physics_scenario.py`, and
  `render_physics_outputs.py` implement simulation and rendering stages.
- `preprocess_physics_outputs.py` writes point clouds and manifest records.
- `clean_border_frames.py` removes invalid border-touching frames.

The launcher does not convert the simulator's +Z-up data into the +Y-up
manifests expected by the thesis training launcher. See
[`datasets/README_preprocess.md`](../../README_preprocess.md#synthetic-physics)
for this reproduction limitation.
