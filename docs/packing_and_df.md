# Packing, Diffusion Forcing, and batch accounting

`train.batch_size_per_gpu` is now a **maximum geometry-bank budget**. A bank is
one object's geometry at one frame, not a whole clip or one of its 512 latent
tokens. A grid with F frames and P parts consumes F * P banks.

All three batched dataset classes use the same best-fit packer. Every eligible
sample reaching the packer is retained once, even when no exact sum fills the
budget. For example, budget 24 accepts standalone 16- and 20-bank clips. The
loader's empty-dictionary placeholders are removed by collation and never reach
the model. They preserve batch boundaries with the existing fixed-entry-count
DataLoaders and `drop_last=True`. Do not shuffle individual packed loader entries.

Eligibility filters still apply, including training splits, object selection,
maximum spatial parts, single-object ratios, and the per-clip memory budget.
This change does not make a clip larger than the budget fit. Normal loader
traversal does not repack the dataset.

The training objective remains an average of each microbatch's mean target loss.
That preserves the configured stochastic source weights; a smaller physics
microbatch is not additionally downweighted by its occupancy. This is explicitly
not a pooled mean over every target in an update. DF already makes the target
count vary even when the geometry-bank count is fixed. Accumulation does not flush
at source-loader boundaries: four successful microbatches form an update when
`GRADIENT_ACCUMULATION_STEPS=4`.

Startup logs report each source's retained samples, batches, bank totals, mean,
minimum, maximum, and partial batches. Saved params also include:

- `train.expected_banks_per_microbatch_per_gpu`
- `train.expected_banks_per_update_per_gpu`

Those expectations use packed-source means and the configured source probabilities.
They describe long-run sampling, not an exact prediction for a finite run or a
sharded rank. `train.total_batch_size` remains the legacy configured capacity.
W&B records the actual accumulation-window counts, averaged across GPU ranks:

- `training/batch/banks_per_update_per_gpu`
- `training/batch/targets_per_update_per_gpu`
- `training/batch/microbatches_per_update`

For ordinary data parallelism, multiply the first metric's running mean by the
number of GPUs to estimate the average global banks per update. Do not multiply
replicated sequence-parallel inputs as though they were independent samples.

## Enabling DF

For a single run, append:

```bash
train.df_enabled=true \
train.df_context_mode=bernoulli_p \
train.df_context_p=0.5
```

For the default of `bash sh/train.sh 4`, change `df_enabled: false` to
`df_enabled: true` under `train` in `configs/test/mf8_mp8_nt512.yaml`. Existing
`df_context_mode` and `df_context_p` values already match the above. This document
does not change the configuration's default. CLI overrides take precedence.

DF is shared by 3D, 4D, single-object, and every physics source in the ordinary
`fgst` mode. No source-specific DF switch is necessary. A singleton
keeps its only bank as a target. The experimental `iabt` mode instead
implements its own context strategy and must explicitly use
`train.df_enabled=false` if the base configuration's default is changed.
