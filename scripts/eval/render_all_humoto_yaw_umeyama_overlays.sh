#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# Compute yaw-only trajectory Umeyama alignment and render a rotating,
# translucent first-shared-frame overlay for existing prepared HUMOTO outputs.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COM4D_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PREP_ROOT="${HUMOTO_INFERENCE_ROOT:-/mnt/mocap_b/work/com4d/outputs/thesis_eval/humoto_late_sequences/inference_part_motion}"
ENV_NAME="${COM4D_RENDER_ENV:-com4d-render}"
PRED_ROOT="$PREP_ROOT/predictions"
GT_ROOT="$PREP_ROOT/humoto_gt"
ALIGN_ROOT="$PREP_ROOT/alignment_diagnostics"
ALLOWED_MODELS=(
  baseline
  deform_base10k_df_refine10k
  deform_base10k_df_tripo_refine10k
  deform_base10k_matrix_teacher_refine10k
)

cd "$COM4D_ROOT"
export PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless

if [[ ! -d "$PRED_ROOT" || ! -d "$GT_ROOT" ]]; then
  echo "Prediction or HUMOTO GT root not found under: $PREP_ROOT" >&2
  exit 1
fi

processed=0
skipped=0

for sample_dir in "$PRED_ROOT"/*; do
  [[ -d "$sample_dir" ]] || continue
  sample="${sample_dir##*/}"
  gt_dir="$GT_ROOT/$sample"
  if [[ ! -d "$gt_dir" ]]; then
    echo "Skipping $sample: no matching HUMOTO GT directory"
    ((skipped += 1))
    continue
  fi
  gt_frames=("$gt_dir"/frame_*.glb)
  if ((${#gt_frames[@]} == 0)); then
    echo "Skipping $sample: no GT frame GLBs in $gt_dir"
    ((skipped += 1))
    continue
  fi

  for pred_dir in "$sample_dir"/*; do
    [[ -d "$pred_dir" ]] || continue
    model="${pred_dir##*/}"
    allowed=false
    for allowed_model in "${ALLOWED_MODELS[@]}"; do
      if [[ "$model" == "$allowed_model" ]]; then
        allowed=true
        break
      fi
    done
    [[ "$allowed" == true ]] || continue

    pred_frames=("$pred_dir"/dynamic/dynamic_scene_frame_*.glb)
    if ((${#pred_frames[@]} == 0)); then
      echo "Skipping $sample / $model: no exported dynamic scene frames"
      ((skipped += 1))
      continue
    fi

    out="$ALIGN_ROOT/$sample/$model/yaw_umeyama"
    metrics="$out/metrics.json"
    gif="$out/gt_surface_overlay_rotating.gif"
    mkdir -p "$out"

    echo "[$sample / $model]"
    if [[ ! -s "$metrics" ]]; then
      echo "  Computing yaw-constrained Umeyama fit"
      micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
        --pred-dir "$pred_dir" \
        --gt-dir "$gt_dir" \
        --output-dir "$out" \
        --alignment yaw_similarity \
        --alignment-up-axis y \
        --alignment-only
    else
      echo "  Reusing existing alignment: $metrics"
    fi

    if [[ ! -s "$gif" ]]; then
      echo "  Rendering rotating surface overlay"
      micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
        --pred-dir "$pred_dir" \
        --gt-dir "$gt_dir" \
        --alignment-metadata "$metrics" \
        --output "$gif" \
        --view-step-degrees 10 \
        --hold-ms 660 \
        --tick-step-m 0.2
    else
      echo "  Already rendered: $gif"
    fi
    ((processed += 1))
  done
done

echo "Finished. Processed $processed prediction types; skipped $skipped missing/incomplete cases."
