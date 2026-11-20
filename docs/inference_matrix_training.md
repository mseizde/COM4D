# Optional inference-matrix training

Select `model.transformer.mixing_mode=inference_matrix`. This changes physics
grid batches only. Ordinary 3D, 4D, and single-object regularization batches retain
their existing forwards. Existing `inference_emulation` and `joint` modes remain
available. No additional learned parameters are introduced.

The physics forward calls the **same `forward_matrix` used by the dynamic
inference pipeline**, through the normal wrapped transformer forward (so
Accelerate/DDP/autocast remain in effect). The shared matrix forward now supports
autograd and gradient checkpointing. It preserves the existing spatial/temporal
layer roles and skip stacks; this mode is axial attention, not a dense attention
operation over every object-frame pair.

## What is matched

- Static objects are identified by dataset `motion_type_ids == 0`, reordered
  before dynamic objects for the matrix call, then restored to dataset order.
- Spatial layers group all objects at each selected frame. Temporal layers group
  each dynamic object across selected frames; static objects do not get temporal
  cross-frame attention.
- Each sample chooses one block aligned to the clip's start, with the pipeline's
  previous-block history and memory trimming. First-block context optionally
  includes a duplicate frame-zero anchor, exactly as the dynamic pipeline does
  when initial dynamic latents are supplied. Future frames are excluded.
- Static geometry uses one clean frame-zero latent bank repeated over time.
  History is clean, but receives the **current diffusion timestep**, not a clean
  timestep embedding. History and static states receive no diffusion loss.
- Current-frame flow targets share initial noise across frames of each object.
  Training samples uniformly from the deployed scheduler's discrete timesteps.
  This replaces the usual density-based timestep sampling on physics batches.
- Before the cutoff, spatial conditioning uses full-frame images and temporal
  dynamic conditioning uses object-local images. At/after the cutoff, both
  branches use local dynamic conditioning, and **both spatial and temporal
  global attention are disabled**, matching the current pipeline's `cutoff` call.
  Static conditioning remains full-frame. Integer cutoff 10 means 11 active
  steps; fractional cutoffs retain the pipeline's normalized semantics.
- CFG training dropout drops a whole sample's conditions. Generated history uses
  observed conditions before training dropout, conditional/unconditional matrix
  calls, the actual RectifiedFlowScheduler, and current-block-only writeback.

The current dynamic matrix pipeline accepts `history_mode`, `history_soft_alpha`,
and `history_renoise_sigma` arguments but does not apply them in its matrix loop.
This mode follows that implemented fixed-history behavior.

## Run the supplied experiment

From the COM4D directory, the supplied script contains the original six-dataset
command, retaining its data mixture, batch budget, optimizer, and disabled
auxiliaries:

```bash
# Attention/block matching with teacher-forced history:
bash sh/train_inference_matrix_interactions.sh

# Closer history-distribution matching with detached model-generated rollouts:
HISTORY_SOURCE=generated bash sh/train_inference_matrix_interactions.sh
```

The latter regenerates all preceding blocks of the sampled clip without
gradients. A second-block example adds 50 conditional and 50 unconditional matrix
forwards at the supplied settings, so it can be much slower. The first block
does not need a preceding rollout. These are separate experiment tags by default.

To modify the original command directly, replace the mixing mode and add:

```bash
model.transformer.mixing_mode=inference_matrix \
train.inference_matrix.block_size=4 \
train.inference_matrix.max_memory_frames=8 \
train.inference_matrix.num_inference_steps=50 \
train.inference_matrix.dynamic_mix_cutoff=10 \
train.inference_matrix.initial_history=true \
train.inference_matrix.history_source=generated \
train.inference_matrix.guidance_scale=7.0
```

Use a new `TAG`. All other arguments in the supplied command can stay as given.
For matched dynamic evaluation, use:

```bash
--dynamic_ar_block_size 4 --dynamic_max_memory_frames 8 \
--dynamic_steps 50 --dynamic_mix_cutoff 10 --dynamic_guidance 7.0
```

The block size of four permits first- and second-block examples within the
existing eight-frame physics clips. The four-frame HuMoTo clips cover only a
first block. History plus current frames must fit the learned frame embedding
table: with these settings the first block uses five entries, the second eight.
Using block size eight with the existing eight-frame clips would never train a
later block. Matching block size eight and memory ten instead requires longer
clips and at least ten frame embeddings. Increasing clip length also requires a
large enough `BATCH_SIZE_PER_GPU`: this loader counts **object-frame banks**, not
scenes, and filters samples that cannot fit that budget. Plan any larger run
around both limits and checkpoint embedding compatibility.

## Remaining gap and supported scope

This provides an identical **dynamic denoiser operation** for the selected input
matrix, not an identical end-to-end sampling distribution. In both history modes,
static scene latents and the initial dynamic anchor come from the VAE-encoded
training geometry, not a generated scene-stage reconstruction. Current targets
remain noisy ground-truth flow-matching examples, not intermediate states from a
generated current-block trajectory. Generated histories are detached and limited
to the sampled clip; long-rollout errors outside it are not trained. Therefore a
negligible train/inference gap, or improved reconstruction, must be established
experimentally and is not guaranteed by this implementation.

The mode currently requires the deployed `-v` objective, full-frame spatial
conditioning, and disabled memory, pose, camera/motion/instance/object-ID extras,
per-block type embeddings, and geometry/representation auxiliaries. It supports
ordinary data parallelism, not sequence parallelism. Static-only physics clips
are rejected; static scene learning remains in the original 3D mixture.
Missing motion labels, changing per-object roles, and excess frame embedding
requirements fail explicitly. Training's existing scheduled validation remains
its ordinary validation path; use dynamic inference for the matched rollout
comparison, including first versus later blocks and boundary consistency.

CPU tests cover inference-forward parity on both sides of the cutoff, object
ordering, initial anchors and trimming, static context, shared noise, target-only
loss selection, exclusion of future frames, CFG/scheduler history writeback,
mixed-size grids, and checkpointed backward gradients. No full GPU training run
or quality comparison is implied by those tests.
