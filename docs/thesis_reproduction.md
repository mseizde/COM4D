# Thesis reproduction guide

This repository extends the upstream [COM4D](https://github.com/insait-institute/COM4D)
implementation. The original system learns spatial composition from static
multi-object scenes and temporal dynamics from single-object sequences. The
thesis adds joint supervision on interacting objects, evaluates FGST and IABT,
and studies Diffusion Forcing (DF) and a REPA-inspired auxiliary loss. It also
adds preprocessing and evaluation for simulated rigid-body interactions and
HUMOTO.

## Where the implementation lives

| Workflow | Main entrypoints | Supporting files |
| --- | --- | --- |
| Original COM4D training | `src/train_com4d.py`, `sh/train.sh` | `configs/sdemb/`, `src/datasets/`, `src/models/`, `src/pipelines/` |
| Thesis interaction training | `sh/train_thesis_variant.sh`, `configs/test/mf8_mp8_nt512.yaml` | `src/train_com4d.py`, `src/utils/inference_matrix_training.py`, `src/utils/training_routes.py` |
| Synthetic physics data | `sh/preprocess_synthetic_physics.sh` | all four procedural collections plus Kubric/GSO generation, preprocessing, and border filtering under `datasets/synthetic/physics/` |
| HUMOTO / animation preparation | `datasets/preprocess/humoto/humoto_json.py`, `datasets/preprocess/humoto/render_humoto_visible_masks.py`, `datasets/preprocess/deformingthings/split_deformingthings_manifest.py` | `datasets/README_preprocess.md`, `datasets/synthetic/physics/README.md` |
| Video inference | `src/inference_com4d.py`, `sh/infer.sh`, `sh/process_video.sh` | `infer.json`, `scripts/inference/` |
| Main thesis evaluation | `sh/evaluate_thesis.sh` | shared metrics in `scripts/eval/`, physics tools in `scripts/eval/physics/`, interaction tools in `scripts/eval/human_interaction/`, and renderers in `scripts/eval/visualization/` |
| Latent precomputation experiment | `datasets/preprocess/precompute_physics_latents.py` | standalone utility for the Appendix D benchmark; the reported main training runs did not use it |
| SAM3D initialization study | `sh/infer_sam3d_first_frame.sh` | five focused helpers under `scripts/inference/sam3d_init/` |
| Supplementary analyses | `scripts/eval/` and `scripts/inference/` | sample manifests and alignment examples alongside the scripts |

The thesis launchers extend the upstream training and inference entrypoints.
The 675-sequence rigid-body dataset, HUMOTO preparation, and evaluation scripts
are documented separately below. The release focuses on the workflows used for
the thesis experiments.

## Data and checkpoints

Datasets, generated renders, manifests containing local machine paths, model
weights, and training outputs are not stored in Git. Prepare the base
Objaverse, 3D-FRONT, DeformingThings4D, and TripoSG/COM4D inputs using the
upstream README and `datasets/README_preprocess.md`. Generate and preprocess
the thesis interaction data using `datasets/synthetic/physics/README.md`.
HUMOTO requires a separate licensed/downloaded copy and its own preprocessing.

The thesis used 675 simulated rigid-body sequences (32,018 retained frames)
and 637 HUMOTO training sequences after filtering. The checked-in sample lists
under `scripts/eval/physics/` define the selected physics evaluation subsets. Training
manifests under `dataset_json/` are intentionally local and must be generated
or configured for the data available to you.

## Training

`src/train_com4d.py` is the shared training implementation. `sh/train.sh`
selects a config and launches it through Accelerate. The thesis launcher
`sh/train_thesis_variant.sh` captures the shared interaction-data mixture and
the four thesis configurations. Each run requires an explicit starting
transformer EMA checkpoint. Friendly names map to the thesis run tags:
`ST1` → `deform_from_base_lr1e5`, `ST+DF` →
`deform_base10k_df_refine10k`, `ST+DF+RA` →
`deform_base10k_df_tripo_refine10k`, and `IA` →
`deform_base10k_matrix_teacher_refine10k`. For example, run ST1 from the
pretrained COM4D weights with:

```bash
bash sh/train_thesis_variant.sh ST1 \
  --checkpoint pretrained_weights/COM4D/transformer_ema
```

Start a second-stage run from the stage-1 checkpoint with:

```bash
bash sh/train_thesis_variant.sh 'ST+DF' \
  --checkpoint outputs/ckpts/deform_from_base_lr1e5/checkpoints/010000/transformer_ema
```

Use `ST+DF+RA` for the REPA-inspired variant or `IA` for inference-aligned
blockwise training. The launcher uses seed 123, batch size 24 per GPU,
gradient accumulation 4, one GPU by default, and the thesis training settings
for all four configurations. IA uses block size 4, up to 8 history frames, a
50-step schedule, and attention mixing cutoff 10. Set `CUDA_VISIBLE_DEVICES`,
`MAX_GPUS`, `BATCH_SIZE_PER_GPU`, `GRADIENT_ACCUMULATION_STEPS`, `TRAIN_STEPS`,
`TRAIN_SEED`, and `TAG` to override defaults. `PRETRAINED_MODEL_PATH` can be
used instead of `--checkpoint`; `PRETRAINED_MODEL_CKPT` selects a checkpoint
within that source. Redirect the original static 3D and single-object 4D
datasets with `DEFORMINGTHINGS_MANIFEST`, `THREE_D_FRONT_MANIFEST`, and
`OBJAVERSE_MANIFEST`.

For details on geometry-bank packing, partial batches, accumulation, and DF
target accounting, see the optional [training implementation note](packing_and_df.md).

For the reported experiments, FGST stage 1 was trained for 10,000 steps. The
ST+DF, ST+DF+RA, and IABT runs each started from that stage-1 checkpoint and
trained for a further 10,000 steps. These are the launcher defaults; override
`TRAIN_STEPS` for shorter runs and use distinct `TAG` values. Keep the original
static 3D and single-object 4D objectives in the training mixture when
reproducing the thesis setup. The `configs/test/` config is a research
configuration, not a replacement for the upstream release schedule documented
in the root README.

Training requires external datasets, TripoSG/COM4D weights, and paths in the
selected YAML/manifest files that resolve on the training machine. Provide
`WANDB_API_KEY` through the shell environment if authenticated W&B logging is
needed; never put credentials in a launcher or config.

## Inference and evaluation

Use `src/inference_com4d.py` for reconstruction and the root README for the
original video preprocessing flow. The main full-thesis evaluation entrypoint
is:

```bash
bash sh/evaluate_thesis.sh
```

It runs the selected physics alignment evaluations, DeformingThings4D and
BEHAVE reconstruction, then the 3D-FRONT MIDI holdout predictions and metrics.
It resumes completed outputs where the child runner supports resume. The
checkpoint and dataset inputs must already exist; the runner checks these
before starting. It does not regenerate the datasets or train the checkpoint.

The default paths are repository-relative. Override them for a different
machine, for example:

```bash
bash sh/evaluate_thesis.sh \
  --checkpoint thesis_ia=/path/to/checkpoint/transformer_ema \
  --output-root /path/to/evaluation-output \
  --gpus 0,1,2,3
```

The default stages are `physics,extended,3dfront`. Select a subset with
`--stages`, for example `--stages physics,3dfront`. Supplementary stages are
`physics-completion` (the larger physics manifest plus failure-rate report),
`behave-human-yaw`, `saved-fit-metrics`, and `explosion-audit`; `--stages all`
selects every stage. The shell orchestration for these stages is consolidated in
`sh/evaluate_thesis.sh`; the Python evaluators are grouped under `scripts/eval/`.

Repeat the command with a different checkpoint tag/path to evaluate another
model. `--local-gpu-ids` overrides the process-local GPU mapping, and
`--3dfront-root` / `--3dfront-manifest` configure the 3D-FRONT stage.
Environment overrides include `COM4D_REPO_ROOT`, `HUMANOID_PREP`,
`ANIMAL_PREP`, `HUMANOID_GT`, `ANIMAL_GT`, `BEHAVE_ROOT`, `INFERENCE_ENV`,
`RENDER_ENV`, and `PHYSICS_SAMPLE_MANIFEST`. Use `--skip-physics`,
`--skip-deforming-behave`, or `--skip-3dfront` to omit stages. Set
`FORCE_PHYSICS=1` to retry physics outputs even when they appear complete.

The SAM3D first-frame workflow takes a prepared sample and explicit checkpoint
and GPU selections, for example:

```bash
bash sh/infer_sam3d_first_frame.sh SAMPLE \
  --input-root /path/to/humoto/inference_part_motion \
  --output-root /path/to/predictions_sam3d_first_frame \
  --sam3d-root /path/to/sam3d_first_frame \
  --checkpoint ia=/path/to/ia/transformer_ema \
  --checkpoint st_df=/path/to/st_df/transformer_ema \
  --gpus 0,1
```

It runs SAM3D and latent preparation on `--sam3d-gpu` (the first listed GPU by
default), then runs up to one COM4D checkpoint per listed GPU concurrently.
Both output roots must be fresh for the selected sample; the launcher refuses
to overwrite existing sample outputs.

## Scope of the release

Keep source code, configs, sample manifests, and documentation in Git. Keep
downloaded datasets, checkpoints, generated predictions, renders, and
machine-specific outputs outside the repository. Teaser frames and masks used
by the README demo are supplied locally and ignored by Git.
