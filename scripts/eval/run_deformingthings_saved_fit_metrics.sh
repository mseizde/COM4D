#!/usr/bin/env bash
set -euo pipefail

# Compute per-frame CD/F-score/voxel-IoU and trajectory discrete Frechet
# distance for every prediction sequence/model that has a saved first-frame fit.
# The saved sidecar's prediction and GT transforms are composed into one fixed
# prediction-to-GT transform; no alignment is refit during evaluation.

REPO=/data/mseizde/com4d/COM4D
ENV_NAME=${ENV_NAME:-com4d-render}
MODEL_TAGS=(
  baseline
  deform_base10k_df_refine10k
  deform_base10k_df_tripo_refine10k
  deform_base10k_matrix_teacher_refine10k
)

run_set() {
  local prep="$1"
  local gt_root="$2"
  local sample model pred gt fit_json out

  for sample_dir in "$prep"/predictions/*; do
    [[ -d "$sample_dir" ]] || continue
    sample=${sample_dir##*/}
    gt="$gt_root/$sample"

    for model in "${MODEL_TAGS[@]}"; do
      pred="$prep/predictions/$sample/$model"
      [[ -d "$pred" ]] || continue

      fit_json="$prep/native_coordinate_overlays/$sample/$model/first_frame_auto_y_scale_translation_icp/human_surface_overlay_rotating.transforms.json"
      if [[ ! -s "$fit_json" ]]; then
        fit_json="$prep/native_coordinate_overlays/$sample/$model/first_frame_fixed_scale_translation_icp/human_surface_overlay_rotating.transforms.json"
      fi
      if [[ ! -s "$fit_json" ]]; then
        echo "ERROR: no saved fit sidecar for $sample/$model" >&2
        return 1
      fi
      if [[ ! -d "$gt" ]]; then
        echo "ERROR: no GT directory $gt" >&2
        return 1
      fi

      out="$prep/metrics_first_frame_fit/$sample/$model"
      mkdir -p "$out"
      echo "Evaluating $sample/$model using $fit_json"

      micromamba run -n "$ENV_NAME" python "$REPO/scripts/eval/evaluate_reconstruction.py" \
        --pred-dir "$pred" \
        --gt-dir "$gt" \
        --output-dir "$out/reconstruction" \
        --pred-scene-glob 'dynamic/object_000/frame_*.glb' \
        --gt-scene-glob 'frame_*.glb' \
        --skip-object-level \
        --fixed-fit-transforms-json "$fit_json" \
        --gt-frame-offset 1 \
        --skip-raw-metrics \
        --core-metrics-only \
        --num-samples 10000 \
        --threshold 0.1 \
        --metric l2 \
        --iou-num-grids 64 \
        --iou-scale 2.0

      micromamba run -n "$ENV_NAME" python "$REPO/scripts/eval/evaluate_physics.py" \
        --inference-dir "$pred" \
        --gt-glb-dir "$gt" \
        --output-dir "$out/trajectory" \
        --trajectory-transform-json "$fit_json" \
        --gt-frame-offset 1 \
        --up-axis y \
        --metadata-up-axis y \
        --alignment-up-axis y \
        --com-method vertex_centroid \
        --trajectory-only
    done
  done
}

cd "$REPO"
run_set \
  /mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_humanoids/inference_part_motion \
  /mnt/mocap_b/work/com4d/datasets/processed/deformingthings/humanoids_scaled
run_set \
  /mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_animals \
  /mnt/mocap_b/work/com4d/datasets/processed/deformingthings/animals_scaled

echo "Evaluation complete. Per-frame reconstruction metrics are under each metrics_first_frame_fit/<sample>/<model>/reconstruction/."
echo "Trajectory discrete Frechet rows are under each metrics_first_frame_fit/<sample>/<model>/trajectory/."
