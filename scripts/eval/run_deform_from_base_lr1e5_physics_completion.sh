#!/usr/bin/env bash
set -euo pipefail

REPO=/data/mseizde/com4d/COM4D
MODEL_TAG=deform_from_base_lr1e5
CHECKPOINT=/mnt/mocap_b/work/com4d/outputs/ckpts/deform_from_base_lr1e5/checkpoints/010000/transformer_ema
EVAL_ROOT=/mnt/mocap_b/work/com4d/outputs/thesis_eval
MANIFEST=scripts/eval/physics_thesis_eval_samples_full.json
LOG=/tmp/deform_from_base_lr1e5_physics_completion.log

cd "$REPO"
[[ -d "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 1; }

export PHYSICS_CHECKPOINT="$CHECKPOINT"
export PHYSICS_MODEL_TAG="$MODEL_TAG"
export PHYSICS_CUDA_VISIBLE_DEVICES=6,7
export PHYSICS_GPU_IDS=0,1
export PHYSICS_PARALLEL_WORKERS=2
export PHYSICS_SAMPLE_MANIFEST="$MANIFEST"

{
  echo "Physics-only ST1 completion run"
  echo "Checkpoint: $CHECKPOINT"
  echo "Prediction GPUs: 6,7 (local CUDA ids 0,1; two workers)"
  echo "Manifest: $MANIFEST (16 General Physics + 60 Kubric/GSO = 76 sequences)"
  echo "Existing complete outputs are reused; missing/incomplete predictions, alignments, and metrics are retried."
  bash scripts/eval/run_physics_deform_from_base_lr1e5_targeted.sh
  python scripts/eval/report_physics_failure_rates.py \
    "$MANIFEST" "$MODEL_TAG" \
    "$EVAL_ROOT/physics_eval" \
    "$EVAL_ROOT/physics_eval_camera_fit_v2"
} 2>&1 | tee "$LOG"

echo "Report log: $LOG"
