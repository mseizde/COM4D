#!/usr/bin/env bash
set -euo pipefail

REPO=/data/mseizde/com4d/COM4D
MODEL_TAG=deform_from_base_lr1e5
CHECKPOINT=/mnt/mocap_b/work/com4d/outputs/ckpts/deform_from_base_lr1e5/checkpoints/010000/transformer_ema
ENV_NAME=com4d-render
INFERENCE_ENV=com4d
GPUS=(4 5 6 7)
CUDA_VISIBLE_GPUS=$(IFS=,; echo "${GPUS[*]}")
LOCAL_GPU_IDS=$(seq -s, 0 $((${#GPUS[@]} - 1)))
LOG_DIR=/tmp/deform_from_base_lr1e5_extended_eval

HUMANOID_PREP=/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_humanoids/inference_part_motion
ANIMAL_PREP=/mnt/mocap_b/work/com4d/outputs/thesis_eval/deformingthings4d_unseen_animals
HUMANOID_GT=/mnt/mocap_b/work/com4d/datasets/processed/deformingthings/humanoids_scaled
ANIMAL_GT=/mnt/mocap_b/work/com4d/datasets/processed/deformingthings/animals_scaled
BEHAVE_ROOT=/data/mseizde/com4d/outputs/evaluation/behave_domain_gap

humanoids=(
  racer_SalsaDancing
  skeletonzombie_GoalkeeperScoop
  sophie_Jumping
  steve_Moonwalk
  styperek_Boxing
  swatguy_RunningToTurn
  vampire_Breakdance1990
  vanguard_JoyfulJump
  warzombie_DancingTwerk
  zlorp_DancingRunningMan
)

behave_samples=(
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

cd "$REPO"
[[ -d "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ -d "$ANIMAL_PREP/predictions" ]] || { echo "Missing animal predictions root: $ANIMAL_PREP/predictions" >&2; exit 1; }
mapfile -t animals < <(find "$ANIMAL_PREP/predictions" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
(( ${#animals[@]} > 0 )) || { echo "No animal samples found under $ANIMAL_PREP/predictions" >&2; exit 1; }
for sample in "${humanoids[@]}"; do
  [[ -d "$HUMANOID_PREP/deformingthings_input/$sample" ]] || { echo "Missing humanoid input: $sample" >&2; exit 1; }
  [[ -s "$HUMANOID_GT/$sample/frame_0001.glb" ]] || { echo "Missing humanoid GT frame: $HUMANOID_GT/$sample/frame_0001.glb" >&2; exit 1; }
done
for sample in "${animals[@]}"; do
  [[ -d "$ANIMAL_PREP/deformingthings_input/$sample" ]] || { echo "Missing animal input: $sample" >&2; exit 1; }
  [[ -s "$ANIMAL_GT/$sample/frame_0001.glb" ]] || { echo "Missing animal GT frame: $ANIMAL_GT/$sample/frame_0001.glb" >&2; exit 1; }
done
[[ -s "$BEHAVE_ROOT/preparation_status.json" ]] || { echo "Missing BEHAVE preparation status: $BEHAVE_ROOT/preparation_status.json" >&2; exit 1; }
python - "$BEHAVE_ROOT/preparation_status.json" <<'PY'
import json, sys
status = json.loads(open(sys.argv[1]).read())
if status.get('status') != 'complete':
    raise SystemExit(f"BEHAVE preparation is not complete: {status.get('status')}")
PY
for sample in "${behave_samples[@]}"; do
  [[ -d "$BEHAVE_ROOT/rendered/humoto_input/$sample" ]] || { echo "Missing BEHAVE rendered input: $sample" >&2; exit 1; }
  [[ -d "$BEHAVE_ROOT/rendered/humoto_gt/$sample" ]] || { echo "Missing BEHAVE rendered GT: $sample" >&2; exit 1; }
  [[ -d "$BEHAVE_ROOT/ground_truth/$sample" ]] || { echo "Missing BEHAVE GT scene: $sample" >&2; exit 1; }
done
mkdir -p "$LOG_DIR"
export PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless

run_deformingthings_sample() {
  local prep="$1" sample="$2" gpu="$3"
  local input_dir="$prep/deformingthings_input/$sample"
  local prediction_root="$prep/predictions"
  local pred_dir
  local fit_json metrics_dir
  local frame_count
  frame_count="$(find "$input_dir/frames" -maxdepth 1 -type f -name 'frame_*.png' | wc -l)"
  (( frame_count > 0 )) || { echo "No input frames for $sample" >&2; return 1; }
  pred_dir="$prediction_root/$sample/$MODEL_TAG"
  fit_json="$prep/native_coordinate_overlays/$sample/$MODEL_TAG/first_frame_auto_y_scale_translation_icp_largest_component/human_surface_overlay_rotating.transforms.json"
  metrics_dir="$prep/metrics_first_frame_fit/$sample/$MODEL_TAG"
  if deformingthings_prediction_complete "$pred_dir" "$frame_count"; then
    echo "Reusing complete DeformingThings4D prediction: $sample/$MODEL_TAG"
    return 0
  fi
  if [[ -s "$fit_json" ]] && deformingthings_metrics_complete \
      "$metrics_dir/reconstruction/summary.csv" "$metrics_dir/trajectory/summary.csv"; then
    echo "Reusing DeformingThings4D sample with complete fit and metrics despite incomplete prediction frames: $sample/$MODEL_TAG"
    return 0
  fi
  mkdir -p "$prediction_root/$sample"
  echo "[$sample] inference on physical GPU $gpu ($frame_count frames)"
  CUDA_VISIBLE_DEVICES="$gpu" micromamba run -n "$INFERENCE_ENV" \
    python src/inference_com4d.py \
    --frames_dir "$input_dir/frames" \
    --masks_dir "$input_dir/masks" \
    --masks_static_dir "$input_dir/masks_static" \
    --output_dir "$prediction_root/$sample" \
    --tag "$MODEL_TAG" --no-timestamp-output \
    --transformer_dir "$CHECKPOINT" \
    --base_weights_dir pretrained_weights/TripoSG \
    --num_tokens 1024 \
    --first_frame_index 0 --frames_start_idx 0 --frames_end_idx "$frame_count" --frame_stride 1 \
    --scene_num_parts 0 --dynamic_num_parts 1 \
    --dynamic_ar_block_size 4 --dynamic_max_memory_frames 8 --dynamic_mix_cutoff 10 \
    --object_only_condition --image_size 518 --device cuda --dtype float16 \
    --no-render_predicted_room --no-room_augment_animations
}

deformingthings_prediction_complete() {
  local pred="$1" frame_count="$2" frame_id frame
  [[ -d "$pred/dynamic/object_000" ]] || return 1
  for ((frame=0; frame<frame_count; frame++)); do
    printf -v frame_id '%03d' "$frame"
    [[ -s "$pred/dynamic/object_000/frame_${frame_id}.glb" ]] || return 1
  done
}

deformingthings_metrics_complete() {
  python - "$1" "$2" <<'PY'
import csv, math, sys
from pathlib import Path
try:
    with Path(sys.argv[1]).open(newline='') as handle:
        reconstruction = next(csv.DictReader(handle))
    with Path(sys.argv[2]).open(newline='') as handle:
        trajectory = next(csv.DictReader(handle))
    fields = (
        'scene_aligned_chamfer_distance_mean',
        'scene_aligned_f_score_mean',
        'scene_aligned_voxel_iou_mean',
    )
    complete = all(math.isfinite(float(reconstruction[field])) for field in fields)
    complete = complete and math.isfinite(float(trajectory['trajectory_discrete_frechet_aligned_mean']))
except (OSError, StopIteration, KeyError, TypeError, ValueError):
    complete = False
raise SystemExit(0 if complete else 1)
PY
}

run_parallel_deformingthings_samples() {
  local prep="$1" kind="$2"
  shift 2
  local -a batch_pids=()
  local batch_index=0 failed=0 sample gpu log_file pid
  mkdir -p "$LOG_DIR/deformingthings_inference"
  for sample in "$@"; do
    gpu="${GPUS[$batch_index]}"
    log_file="$LOG_DIR/deformingthings_inference/${kind}_${sample}.log"
    run_deformingthings_sample "$prep" "$sample" "$gpu" >"$log_file" 2>&1 &
    pid=$!
    batch_pids+=("$pid")
    batch_index=$((batch_index + 1))
    if (( batch_index == ${#GPUS[@]} )); then
      for pid in "${batch_pids[@]}"; do
        if ! wait "$pid"; then failed=1; fi
      done
      (( failed == 0 )) || return 1
      echo "Completed a $kind inference batch; logs: $LOG_DIR/deformingthings_inference"
      batch_pids=()
      batch_index=0
      failed=0
    fi
  done
  for pid in "${batch_pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
  done
  (( failed == 0 )) || return 1
  echo "Completed all $kind inference; logs: $LOG_DIR/deformingthings_inference"
}

echo "=== DeformingThings4D humanoids: ${#humanoids[@]} samples across GPUs ${GPUS[*]} ==="
run_parallel_deformingthings_samples "$HUMANOID_PREP" humanoid "${humanoids[@]}"

echo "=== DeformingThings4D animals: ${#animals[@]} samples across GPUs ${GPUS[*]} ==="
run_parallel_deformingthings_samples "$ANIMAL_PREP" animal "${animals[@]}"

render_deformingthings_and_metrics() {
  local prep="$1" gt_root="$2" offset="$3"
  shift 3
  local sample pred gt fit_dir fit_gif fit_json out
  for sample in "$@"; do
    pred="$prep/predictions/$sample/$MODEL_TAG"
    gt="$gt_root/$sample"
    fit_dir="$prep/native_coordinate_overlays/$sample/$MODEL_TAG/first_frame_auto_y_scale_translation_icp_largest_component"
    fit_gif="$fit_dir/human_surface_overlay_rotating.gif"
    fit_json="$fit_dir/human_surface_overlay_rotating.transforms.json"
    out="$prep/metrics_first_frame_fit/$sample/$MODEL_TAG"

    [[ -d "$pred/dynamic/object_000" ]] || { echo "Missing prediction: $pred/dynamic/object_000" >&2; return 1; }
    [[ -d "$gt" ]] || { echo "Missing GT: $gt" >&2; return 1; }
    [[ -s "$gt/frame_000${offset}.glb" || -s "$gt/frame_0001.glb" ]] || { echo "Missing first GT frame in $gt" >&2; return 1; }

    if [[ -s "$fit_json" ]] && deformingthings_metrics_complete \
        "$out/reconstruction/summary.csv" "$out/trajectory/summary.csv"; then
      echo "Reusing complete DeformingThings4D metrics and fit: $sample/$MODEL_TAG"
      continue
    fi

    echo "Fitting and rendering DeformingThings4D overlay: $sample/$MODEL_TAG"
    micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
      --pred-dir "$pred" --gt-dir "$gt" --pred-track object_000 \
      --no-alignment --gt-frame-offset "$offset" --normalize-from-first-gt-frame \
      --height-axis y --scale-multiplier 1.0 --fit-prediction-component largest \
      --output "$fit_gif" --view-step-degrees 10 --hold-ms 660 --tick-step-m 0.2 \
      --title-prefix "Automatic Y-scale; largest prediction component; first-frame translation ICP"

    [[ -s "$fit_json" ]] || { echo "Missing fit transform: $fit_json" >&2; return 1; }
    mkdir -p "$out"
    echo "Computing DeformingThings4D reconstruction and trajectory metrics: $sample/$MODEL_TAG"
    micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
      --pred-dir "$pred" --gt-dir "$gt" --output-dir "$out/reconstruction" \
      --pred-scene-glob 'dynamic/object_000/frame_*.glb' --gt-scene-glob 'frame_*.glb' \
      --skip-object-level --fixed-fit-transforms-json "$fit_json" \
      --gt-frame-offset "$offset" --skip-raw-metrics --core-metrics-only \
      --num-samples 10000 --threshold 0.1 --metric l2 --iou-num-grids 64 --iou-scale 2.0

    micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_physics.py \
      --inference-dir "$pred" --gt-glb-dir "$gt" --output-dir "$out/trajectory" \
      --trajectory-transform-json "$fit_json" --gt-frame-offset "$offset" \
      --up-axis y --metadata-up-axis y --alignment-up-axis y \
      --com-method vertex_centroid --trajectory-only
  done
}

render_deformingthings_and_metrics "$HUMANOID_PREP" "$HUMANOID_GT" 1 "${humanoids[@]}" \
  2>&1 | tee "$LOG_DIR/humanoids_metrics_and_overlays.log"
render_deformingthings_and_metrics "$ANIMAL_PREP" "$ANIMAL_GT" 1 "${animals[@]}" \
  2>&1 | tee "$LOG_DIR/animals_metrics_and_overlays.log"

echo "=== BEHAVE single-checkpoint inference across GPUs ${GPUS[*]} ==="
behave_inference_args=(
  --dataset-kind humoto --humoto-mask-mode prepared
  --humoto-prepared-root "$BEHAVE_ROOT/rendered"
  --eval-root "$BEHAVE_ROOT/rendered"
  --no-discover-prediction-models --model "$MODEL_TAG=$CHECKPOINT"
  --skip-prepare-input --only-inference --reuse-predictions
  --parallel-workers "${#GPUS[@]}" --gpu-ids "$LOCAL_GPU_IDS" --input-mode symlink
)
for sample in "${behave_samples[@]}"; do behave_inference_args+=(--sample "$sample"); done
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_GPUS" TORCHINDUCTOR_COMPILE_THREADS=1 \
  micromamba run -n "$INFERENCE_ENV" python scripts/eval/run_physics_statistical_eval.py \
  "${behave_inference_args[@]}" 2>&1 | tee "$LOG_DIR/behave_inference.log"

# The statistical runner records failed inference jobs but continues. A BEHAVE
# sample can therefore leave no dynamic prediction directory, which would make
# the metrics loop below abort the entire thesis evaluation. Retry any such
# sample alone on physical GPU 7, avoiding contention with the four-way batch.
for sample in "${behave_samples[@]}"; do
  pred="$BEHAVE_ROOT/rendered/predictions/$sample/$MODEL_TAG"
  if [[ ! -d "$pred/dynamic" ]] || ! find "$pred/dynamic" -type f -name '*.glb' -print -quit | grep -q .; then
    echo "Retrying missing BEHAVE prediction serially on physical GPU 7: $sample"
    retry_args=(
      --dataset-kind humoto --humoto-mask-mode prepared
      --humoto-prepared-root "$BEHAVE_ROOT/rendered"
      --eval-root "$BEHAVE_ROOT/rendered"
      --no-discover-prediction-models --model "$MODEL_TAG=$CHECKPOINT"
      --skip-prepare-input --only-inference --force
      --parallel-workers 1 --gpu-ids 3 --input-mode symlink
      --sample "$sample"
    )
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_GPUS" TORCHINDUCTOR_COMPILE_THREADS=1 \
      micromamba run -n "$INFERENCE_ENV" python scripts/eval/run_physics_statistical_eval.py \
      "${retry_args[@]}" 2>&1 | tee "$LOG_DIR/behave_retry_${sample}.log" || true
  fi
done

echo "=== BEHAVE first-human-frame fit, reconstruction/trajectory metrics, and yaw-180 overlays ==="
BEHAVE_SKIPPED_FILE="$LOG_DIR/behave_skipped_metrics.txt"
: > "$BEHAVE_SKIPPED_FILE"
for sample in "${behave_samples[@]}"; do
  pred="$BEHAVE_ROOT/rendered/predictions/$sample/$MODEL_TAG"
  gt="$BEHAVE_ROOT/ground_truth/$sample"
  diag="$BEHAVE_ROOT/alignment_diagnostics/$sample/$MODEL_TAG"
  fit_dir="$diag/human_first_frame_gt_norm"
  fit_gif="$fit_dir/human_surface_overlay_rotating.gif"
  fit_json="$fit_dir/human_surface_overlay_rotating.transforms.json"
  out="$BEHAVE_ROOT/alignment_diagnostics/derived_metrics/reconstruction_human_fit_combined/$sample/$MODEL_TAG"
  traj_out="$BEHAVE_ROOT/alignment_diagnostics/derived_metrics/trajectory_human_fit_combined/$sample/$MODEL_TAG"

  if [[ ! -d "$pred/dynamic" ]]; then
    echo "Skipping BEHAVE metrics for $sample after serial retry; no prediction at $pred/dynamic" >&2
    printf '%s\n' "$sample" >> "$BEHAVE_SKIPPED_FILE"
    continue
  fi
  [[ -d "$gt" ]] || { echo "Missing BEHAVE GT: $gt" >&2; exit 1; }

  yaw_dir="$diag/human_first_frame_yaw180_auto_y_scale_translation_icp_largest_component"
  yaw_gif="$yaw_dir/human_surface_overlay_rotating.gif"
  if [[ -s "$fit_json" && -s "$out/summary.csv" && -s "$traj_out/summary.csv" ]]; then
    echo "Reusing complete BEHAVE fit and metrics: $sample/$MODEL_TAG"
    if [[ ! -s "$yaw_gif" ]]; then
      micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
        --pred-dir "$pred" --gt-dir "$gt" --pred-track object_000 --gt-track object_000 \
        --no-alignment --gt-yaw-degrees 180 --normalize-from-first-gt-frame \
        --height-axis y --scale-multiplier 1.0 --fit-prediction-component largest \
        --output "$yaw_gif" \
        --view-step-degrees 10 --hold-ms 660 --tick-step-m 0.2 \
        --title-prefix "GT yaw 180; automatic Y-scale; largest human prediction component; first-frame translation ICP"
    fi
    continue
  fi

  micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
    --pred-dir "$pred" --gt-dir "$gt" --pred-track object_000 --gt-track object_000 \
    --no-alignment --normalize-from-first-gt-frame --height-axis y --scale-multiplier 1.0 \
    --fit-prediction-component largest --output "$fit_gif" \
    --view-step-degrees 10 --hold-ms 660 --tick-step-m 0.2 \
    --title-prefix "Automatic Y-scale; largest human prediction component; first-frame translation ICP"
  [[ -s "$fit_json" ]] || { echo "Missing BEHAVE fit transform: $fit_json" >&2; exit 1; }

  micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
    --pred-dir "$pred" --gt-dir "$gt" --output-dir "$out" \
    --pred-scene-glob 'dynamic/dynamic_scene_frame_*.glb' --gt-scene-glob 'frame_*.glb' \
    --fixed-fit-transforms-json "$fit_json" --gt-frame-offset 0 \
    --skip-raw-metrics --skip-object-level --core-metrics-only \
    --num-samples 10000 --threshold 0.1 --metric l2 --iou-num-grids 64 --iou-scale 2.0

  micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_physics.py \
    --inference-dir "$pred" --gt-glb-dir "$gt" --output-dir "$traj_out" \
    --trajectory-transform-json "$fit_json" --gt-frame-offset 0 \
    --up-axis y --metadata-up-axis y --alignment-up-axis y \
    --com-method vertex_centroid --trajectory-only

  yaw_dir="$diag/human_first_frame_yaw180_auto_y_scale_translation_icp_largest_component"
  if [[ ! -s "$yaw_dir/human_surface_overlay_rotating.gif" ]]; then
  micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
    --pred-dir "$pred" --gt-dir "$gt" --pred-track object_000 --gt-track object_000 \
    --no-alignment --gt-yaw-degrees 180 --normalize-from-first-gt-frame \
    --height-axis y --scale-multiplier 1.0 --fit-prediction-component largest \
    --output "$yaw_dir/human_surface_overlay_rotating.gif" \
    --view-step-degrees 10 --hold-ms 660 --tick-step-m 0.2 \
    --title-prefix "GT yaw 180; automatic Y-scale; largest human prediction component; first-frame translation ICP"
  fi
done 2>&1 | tee "$LOG_DIR/behave_metrics_and_overlays.log"

if [[ -s "$BEHAVE_SKIPPED_FILE" ]]; then
  echo "DeformingThings4D evaluation complete. Some BEHAVE samples still lack predictions; see $BEHAVE_SKIPPED_FILE."
else
  echo "Extended single-checkpoint evaluation complete. Results are under the DeformingThings4D and BEHAVE roots; logs are in $LOG_DIR."
fi
