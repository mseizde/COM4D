# Evaluation scripts

[`sh/evaluate_thesis.sh`](../../sh/evaluate_thesis.sh) is the end-to-end
entry point for the thesis evaluations. It runs metric evaluation and the
input-preparation stages needed by those metrics. Evaluation-specific input
preparation lives beside its evaluator because it prepares held-out GT,
predictions, and alignments; general dataset preparation remains under
`datasets/preprocess/`.

The files are grouped by workflow:

- **Shared metrics and orchestration (this directory):**
  `evaluate_reconstruction.py`, `evaluate_reconstruction_batch.py`,
  `evaluate_3dfront_checkpoints.py`, and `run_benchmark.py`.
- **`physics/`:** physics sample manifests, GT and prediction preparation,
  physics metrics, sequence statistics, and failure diagnostics.
- **`human_interaction/`:** BEHAVE and HUMOTO preparation, alignment, and
  paired domain-gap evaluation.
- **`visualization/`:** common reconstruction and qualitative renderers used
  by physics, BEHAVE, and HUMOTO workflows.

The physics pipeline shares some visualization helpers across datasets. The
scripts call one another using explicit paths; start the full thesis workflow
through `sh/evaluate_thesis.sh` or consult the command examples in each
script’s help text for a narrower run.
