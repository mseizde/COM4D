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
`inference_emulation` mode. No source-specific DF switch is necessary. A singleton
keeps its only bank as a target. The experimental `inference_matrix` mode instead
implements its own context strategy and must explicitly use
`train.df_enabled=false` if the base configuration's default is changed.

## Learning rate

Square-root LR scaling is an experiment, not a requirement for domain fine-tuning.
Assuming a reference global batch of 200 banks/update, the capacity calculation is
`1e-5 * sqrt(96 / 200) = 6.9282e-6`. With partial batches, use the estimated or
measured average global banks/update for this rough calculation rather than the
capacity. Choose one LR for the run (with its warmup); do not jitter it every
microbatch. The current equal-microbatch weighting, correlated frames, differing
source distributions, and variable DF target counts prevent this number from
being an exact optimizer-noise equivalence.

Keep units consistent: do not divide measured DF target counts by a reference of
200 total banks. The public launcher implies 200 on one GPU, but the paper's
reported batch of 50 does not independently establish the historical checkpoint's
accumulation settings. `--scale_lr` is the older **linear** capacity/256 rule; it
does not implement this square-root calculation. Set `optimizer.lr` explicitly.

Restart or resume with the updated code for new packing and DF settings to apply.
Existing training processes keep their already constructed datasets and settings.
