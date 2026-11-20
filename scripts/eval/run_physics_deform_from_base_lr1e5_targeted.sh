#!/usr/bin/env bash
set -euo pipefail

REPO=/data/mseizde/com4d/COM4D
CHECKPOINT=/mnt/mocap_b/work/com4d/outputs/ckpts/deform_from_base_lr1e5/checkpoints/010000/transformer_ema
MODEL_TAG=deform_from_base_lr1e5
CUDA_VISIBLE_DEVICES=${PHYSICS_CUDA_VISIBLE_DEVICES:-4,5,6,7}
GPU_IDS=${PHYSICS_GPU_IDS:-0,1,2,3}
PARALLEL_WORKERS=${PHYSICS_PARALLEL_WORKERS:-4}

PHYSICS_EVAL_ROOT=/mnt/mocap_b/work/com4d/outputs/thesis_eval/physics_eval
CAMERA_FIT_ROOT=/mnt/mocap_b/work/com4d/outputs/thesis_eval/physics_eval_camera_fit_v2
# Both alignment protocols receive their sample IDs from this one manifest.
SAMPLE_MANIFEST=${PHYSICS_SAMPLE_MANIFEST:-scripts/eval/physics_thesis_eval_samples.json}
cd "$REPO"

load_sample_ids() {
  python - "$SAMPLE_MANIFEST" "$1" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
dataset = sys.argv[2]
samples = manifest.get(dataset)
if not isinstance(samples, list) or not samples or len(samples) != len(set(samples)):
    raise SystemExit(f"Invalid or duplicate sample list for {dataset!r} in {sys.argv[1]}")
print(",".join(samples))
PY
}

PHYSICS_EVAL_IDS=$(load_sample_ids physics_eval)
CAMERA_FIT_IDS=$(load_sample_ids physics_eval_camera_fit_v2)
[[ -d "$CHECKPOINT" ]] || { echo "Missing checkpoint directory: $CHECKPOINT" >&2; exit 1; }

check_samples() {
  local root="$1" ids="$2" sample
  [[ -d "$root/gt_raw" ]] || { echo "Missing dataset root: $root/gt_raw" >&2; exit 1; }
  IFS=, read -r -a sample_ids <<< "$ids"
  for sample in "${sample_ids[@]}"; do
    [[ -d "$root/gt_raw/$sample" ]] || { echo "Missing requested sample: $root/gt_raw/$sample" >&2; exit 1; }
    [[ -s "$root/gt_raw/$sample/physics_metadata.json" ]] || { echo "Missing physics metadata: $root/gt_raw/$sample/physics_metadata.json" >&2; exit 1; }
  done
}

split_samples_by_context() {
  python - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "gt_raw"
sample_ids = [name for name in sys.argv[2].split(",") if name]
standard, static = [], []
for sample in sample_ids:
    metadata = json.loads((root / sample / "physics_metadata.json").read_text())
    objects = metadata.get("objects", {})
    render_objects = metadata.get("render_objects", list(objects))
    static_names = [
        name for name in render_objects
        if name != "floor" and name in objects and isinstance(objects[name], dict)
        and not bool(objects[name].get("dynamic", str(name).startswith("ball_")))
    ]
    (static if static_names else standard).append(sample)
print(",".join(standard), "\t", ",".join(static), sep="")
PY
}

run_dataset() {
  local root="$1" ids="$2" log_prefix="$3" standard_ids static_ids
  check_samples "$root" "$ids"
  IFS=$'\t' read -r standard_ids static_ids < <(split_samples_by_context "$root" "$ids")
  echo "Context routing for $root: standard=$(tr ',' '\n' <<< "$standard_ids" | sed '/^$/d' | wc -l), static=$(tr ',' '\n' <<< "$static_ids" | sed '/^$/d' | wc -l)"

  if [[ -n "$standard_ids" ]]; then
    export PHYSICS_SAMPLE_IDS="$standard_ids"
    echo "=== $root: standard-context first-frame evaluation (no static objects) ==="
    bash scripts/eval/run_physics_first_frame_pipeline.sh \
      "$root" "$CUDA_VISIBLE_DEVICES" "$GPU_IDS" "$PARALLEL_WORKERS" \
      2>&1 | tee "/tmp/${log_prefix}_first_frame.log"

    echo "=== $root: standard-context yaw trajectory evaluation (no static objects) ==="
    PHYSICS_YAW_CONTEXT_MODE=standard bash scripts/eval/run_physics_yaw_trajectory_eval.sh \
      "$root" 2>&1 | tee "/tmp/${log_prefix}_yaw_standard.log"
  else
    echo "No no-static cases for standard-context evaluation in $root"
  fi

  if [[ -n "$static_ids" ]]; then
    export PHYSICS_SAMPLE_IDS="$static_ids"
    echo "=== $root: static-context first-frame evaluation ==="
    bash scripts/eval/run_physics_first_frame_static_context_pipeline.sh \
      "$root" "$CUDA_VISIBLE_DEVICES" "$GPU_IDS" "$PARALLEL_WORKERS" \
      2>&1 | tee "/tmp/${log_prefix}_static_context.log"

    echo "=== $root: static-context yaw trajectory evaluation ==="
    PHYSICS_YAW_CONTEXT_MODE=static bash scripts/eval/run_physics_yaw_trajectory_eval.sh \
      "$root" 2>&1 | tee "/tmp/${log_prefix}_yaw_static.log"
  else
    echo "No static-object cases for static-context evaluation in $root"
  fi
}

export PHYSICS_CHECKPOINT="$CHECKPOINT"
export PHYSICS_MODEL_TAG="$MODEL_TAG"
run_dataset "$PHYSICS_EVAL_ROOT" "$PHYSICS_EVAL_IDS" physics_eval
run_dataset "$CAMERA_FIT_ROOT" "$CAMERA_FIT_IDS" physics_camera_fit_v2

echo "Targeted single-checkpoint physics evaluation complete."
