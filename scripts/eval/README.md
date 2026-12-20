# Evaluation scripts

The full thesis evaluation is orchestrated by [`sh/evaluate_thesis.sh`](../../sh/evaluate_thesis.sh).
It reuses existing predictions and runs the missing stages for physics,
DeformingThings4D, BEHAVE, and 3D-FRONT. Run it from the repository root; see
[`docs/thesis_reproduction.md`](../../docs/thesis_reproduction.md) for the
checkpoint and environment setup.

The Python files in this directory are workflow steps and supporting analyses,
not independent top-level entry points. Their current groups are:

- **Physics input preparation:** `prepare_physics_*`, `prepare_manifest_inference_input.py`,
  and `split_physics_manifest.py` build aligned inputs, GT geometry, and metric
  records for synthetic interaction sequences.
- **Physics metrics and diagnostics:** `evaluate_physics.py`,
  `run_physics_statistical_eval.py`, `recompute_first_frame_fit_trajectory_metrics.py`,
  `report_physics_failure_rates.py`, and `audit_dynamic_explosions.py` compute or
  summarize physics results.
- **BEHAVE and HUMOTO preparation:** `prepare_behave_*`,
  `prepare_humoto_motion_inference.py`, `fit_behave_human_yaw_transform.py`,
  and `run_behave_domain_gap.py` prepare and evaluate interaction sequences.
- **Shared reconstruction metrics:** `evaluate_reconstruction.py`,
  `evaluate_reconstruction_batch.py`, and `evaluate_3dfront_checkpoints.py`.
- **Rendering and selected qualitative cases:** files beginning with `render_`,
  plus `generate_physics_compare_cases.py` and `run_manual_behave_alignment.py`.
- **Evaluation selections:** `physics_thesis_eval_samples*.json` and
  `manual_behave_alignment_examples.json` store fixed sample lists used by the
  workflows.

Several scripts prepare evaluator inputs rather than dataset training data.
The actual synthetic physics training preprocessing lives under
`datasets/synthetic/physics/` and is launched by
[`sh/preprocess_synthetic_physics.sh`](../../sh/preprocess_synthetic_physics.sh).
