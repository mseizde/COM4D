# Evaluation scripts

[`sh/evaluate_thesis.sh`](../../sh/evaluate_thesis.sh) is the end-to-end
entry point for the thesis evaluations. It runs metric evaluation and the
input-preparation stages needed by those metrics. Evaluation-specific input
preparation lives beside its evaluator because it prepares held-out GT,
predictions, and alignments; general dataset preparation remains under
`datasets/preprocess/`.

The files are grouped by workflow:

- **Shared metrics and orchestration (this directory):**
  `evaluate_reconstruction.py` handles mesh metrics shared by dynamic and
  static evaluations; `evaluate_3dfront_checkpoints.py` implements the
  3D-FRONT protocol; `run_benchmark.py` is the general single-entry benchmark
  runner.
- **`physics/`:** physics sample manifests, GT and prediction preparation,
  physics metrics, sequence statistics, and failure diagnostics.
- **`human_interaction/`:** BEHAVE and HUMOTO evaluation-input preparation
  and BEHAVE alignment helpers.
- **`visualization/`:** common reconstruction and qualitative renderers used
  by physics, BEHAVE, and HUMOTO workflows.

Evaluation preparation remains here when it constructs inputs specific to a
held-out evaluation, such as alignment transforms or prediction/GT metric
views. `datasets/preprocess/` remains responsible for building the training
datasets. The physics statistical runner calls shared renderers from
`visualization/`; start the full thesis workflow through
`sh/evaluate_thesis.sh` or use an individual script's help for a targeted run.
