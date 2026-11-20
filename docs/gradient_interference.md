# Training gradient diagnostic

Enable in the existing DF + TripoSG training command:

```bash
train.gradient_interference.enabled=true \
train.gradient_interference.every_n_steps=100
```

The probe runs on the final microbatch of the next eligible optimizer update
at or after step 100, then waits at least another 100 updates. Alignment must
be active on that microbatch (e.g. a physics/HUMOTO batch for `modes=[physics]`),
or rigid-canonical supervision must be active. No canonical fusion is required
for alignment diagnostics. Diagnostic records are sent to W&B even when the
ordinary logging interval does not coincide with the probe.

W&B keys start with `training/gradient_interference/`:

- `representation/{cosine,norm_ratio,base_norm,weighted_aux_norm,cosine_valid}`:
  combined **weighted** direct + relational gradient versus the base diffusion
  gradient. Under DF, base loss is reduced over noisy targets only.
- `direct/...` and `relational/...`: each weighted auxiliary versus base loss.
- `direct_vs_relational/...`: relational versus direct; here `base_norm` means
  the direct gradient norm and `norm_ratio` is relational/direct.
- `by_source/<manifest-stem>/...`: the same metrics split by dataset source.
- `sampled_microbatch=1`, `rank`, `source`, `probe_scalars`: measurement context.

Cosines are undefined (`NaN`, `cosine_valid=0`) if a norm is <= 1e-12 or a
gradient is nonfinite. A zero auxiliary can have norm ratio zero; a near-zero
base gives an undefined ratio. Missing gradient paths count as zero coordinates;
`shared_scalars` records the structurally shared coordinates for each pair.

The default alignment probe uses `blocks.0.norm1.weight` and the configured
feature-tap blocks' `norm1.weight` (blocks 9 and 15 for the proposed command).
These are a small parameter subset, not the entire model gradient. Override
`train.gradient_interference.parameter_names` with a list if needed. The VAE
and alignment projector are excluded. Canonical-only runs keep the old probe
defaults, and the previous canonical metric names remain available.

The diagnostic uses extra `autograd.grad` traversals on the existing graph,
retains it for the ordinary backward, and never writes parameter `.grad` or
changes the loss. AMP's current loss scale is used for the traversals, then
removed from the reported gradients. This avoids unnecessary FP16 underflow.
Representation gradients are summed from direct and relational gradients,
without another traversal. Expect some overhead on sampled steps, especially
with gradient checkpointing; runtime overhead has not been GPU-benchmarked.

Measurements are **rank-local, sampled microbatch loss gradients**, before
accumulation, clipping, and Adam preconditioning. They are not the actual
optimizer update or a distributed/full-model gradient. W&B logs rank zero's
sample; the supplied single-GPU command avoids cross-rank interpretation.
Alignment includes clean DF context as well as targets, matching training.

Positive cosine indicates local objective agreement, not guaranteed validation
improvement. Interpret cosine together with weighted norm ratio and dataset,
and evaluate held-out reconstruction/rollout quality. This feature performs no
gradient surgery or automatic loss reweighting.
