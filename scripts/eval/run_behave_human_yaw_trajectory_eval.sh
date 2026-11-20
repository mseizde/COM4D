#!/usr/bin/env bash
set -euo pipefail

# Fit one global yaw + translation (scale fixed to one) from the human trajectory only,
# evaluate trajectory metrics under that transform, and render human-only overlays.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COM4D_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
ROOT="${BEHAVE_DOMAIN_GAP_ROOT:-/data/mseizde/com4d/outputs/evaluation/behave_domain_gap}"
ENV_NAME="${COM4D_RENDER_ENV:-com4d-render}"
PRED_ROOT="$ROOT/rendered/predictions"
GT_ROOT="$ROOT/ground_truth"
ALIGN_ROOT="$ROOT/alignment_diagnostics"

MODELS=(
  baseline
  deform_base10k_df_refine10k
  deform_base10k_df_tripo_refine10k
  deform_base10k_matrix_teacher_refine10k
)
SAMPLES=(
  Date03_Sub03_chairblack_lift_k0_window00
  Date03_Sub03_suitcase_move_k0_window00
  Date05_Sub06_backpack_back_k0_video_016_021
  Date05_Sub06_tablesmall_lift_k0_video_002_012
  Date06_Sub07_monitor_move_k0_sec045_050
  Date06_Sub07_trashbin_k0_video_036_045
  Date06_Sub07_yogaball_play_k0_video_009_018
  Date07_Sub04_boxlarge_k0_video_030_040
  Date07_Sub04_tablesquare_move_k0_sec029_036
  Date07_Sub04_toolbox_lift_k0_video_001_009
)

cd "$COM4D_ROOT"
export PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless

for sample in "${SAMPLES[@]}"; do
  gt_dir="$GT_ROOT/$sample"
  [[ -d "$gt_dir" ]] || { echo "Skipping $sample: missing GT $gt_dir"; continue; }

  for model in "${MODELS[@]}"; do
    pred_dir="$PRED_ROOT/$sample/$model"
    [[ -d "$pred_dir/dynamic" ]] || { echo "Skipping $sample/$model: missing prediction"; continue; }

    out="$ALIGN_ROOT/$sample/$model/human_yaw_umeyama"
    metrics="$out/metrics.json"
    trajectory_out="$out/trajectory_metrics"
    overlay="$out/human_surface_overlay_rotating.gif"
    mkdir -p "$out"

    if [[ ! -s "$metrics" ]]; then
      echo "[$sample / $model] Fitting one fixed-scale yaw + translation transform to object_000"
      micromamba run -n "$ENV_NAME" python scripts/eval/fit_behave_human_yaw_transform.py \
        --pred-dir "$pred_dir" \
        --gt-dir "$gt_dir" \
        --output "$metrics" \
        --track object_000 \
        --up-axis y
    else
      echo "[$sample / $model] Reusing human-only alignment $metrics"
    fi

    echo "[$sample / $model] Computing trajectory metrics with that fixed transform"
    micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_physics.py \
      --inference-dir "$pred_dir" \
      --gt-glb-dir "$gt_dir" \
      --output-dir "$trajectory_out" \
      --trajectory-alignment yaw_similarity \
      --trajectory-transform-json "$metrics" \
      --up-axis y \
      --metadata-up-axis y \
      --alignment-up-axis y \
      --com-method vertex_centroid

    if [[ ! -s "$overlay" ]]; then
      echo "[$sample / $model] Rendering human-only alignment overlay"
      micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
        --pred-dir "$pred_dir" \
        --gt-dir "$gt_dir" \
        --alignment-metadata "$metrics" \
        --pred-track object_000 \
        --gt-track object_000 \
        --output "$overlay" \
        --view-step-degrees 10 \
        --hold-ms 660 \
        --tick-step-m 0.2 \
        --title-prefix "Human-only yaw + translation fit (scale fixed)"
    else
      echo "[$sample / $model] Reusing overlay $overlay"
    fi
  done
done

echo "Done. Human-only alignment JSON, trajectory metrics, and overlays are under $ALIGN_ROOT/<sample>/<model>/human_yaw_umeyama/"
