# Dataset preparation

Dataset preparation is grouped by the kind of data being produced:

- [`README_preprocess.md`](README_preprocess.md) covers 3D-FRONT,
  DeformingThings4D, Objaverse, HUMOTO, and synthetic physics training data.
  Dataset-specific asset conversion and manifest tools are grouped under
  `preprocess/3dfront/`, `preprocess/deformingthings/`, `preprocess/humoto/`,
  and `preprocess/objaverse/`; shared utilities remain directly under
  `preprocess/`. The simulator, renderer, and physics processors live in
  `synthetic/physics/`.
- [`README_synthetic.md`](README_synthetic.md) documents the original COM4D
  scene-generation and rendering utilities in `synthetic/gen.py` and
  `synthetic/render.py`. This is separate from the thesis interaction data.
- The thesis synthetic physics pipeline is launched with
  [`../sh/preprocess_synthetic_physics.sh`](../sh/preprocess_synthetic_physics.sh).
  It generates the four procedural interaction collections and the Kubric/GSO
  collection.
