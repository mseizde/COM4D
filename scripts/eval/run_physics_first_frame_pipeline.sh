#!/usr/bin/env bash
set -euo pipefail

if (($# != 4)); then
  echo "Usage: $0 DATASET_ROOT CUDA_VISIBLE_DEVICES GPU_IDS PARALLEL_WORKERS" >&2
  exit 2
fi

REPO=/data/mseizde/com4d/COM4D
DATASET_ROOT=$1
CUDA_VISIBLE_DEVICES=$2
GPU_IDS=$3
PARALLEL_WORKERS=$4
RUN_ROOT="$DATASET_ROOT/inference_4models"
BLENDER=/data/mseizde/com4d/tools/blender-3.6.5-linux-x64/blender
BLEND=datasets/synthetic/physics/physics_scene.blend
RENDERER=datasets/synthetic/physics/render_physics_outputs.py
PREPARE_GT=scripts/eval/prepare_physics_dynamic_gt_scenes.py
ENV_NAME=com4d-render
EXPECTED_FRAMES=48

cd "$REPO"
export PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless

if [[ -n "${PHYSICS_CHECKPOINT:-}" ]]; then
  MODEL_TAG="${PHYSICS_MODEL_TAG:-custom_checkpoint}"
  [[ -d "$PHYSICS_CHECKPOINT" ]] || { echo "Missing checkpoint directory: $PHYSICS_CHECKPOINT" >&2; exit 1; }
  models=("$MODEL_TAG")
else
models=(
  baseline
  deform_base10k_df_refine10k
  deform_base10k_df_tripo_refine10k
  deform_base10k_matrix_teacher_refine10k
)
fi

model_arg() {
  if [[ -n "${PHYSICS_CHECKPOINT:-}" ]]; then
    echo "$MODEL_TAG=$PHYSICS_CHECKPOINT"
    return
  fi
  case "$1" in
    baseline) echo "baseline=/data/mseizde/com4d/COM4D/pretrained_weights/COM4D/transformer_ema" ;;
    deform_base10k_df_refine10k) echo "deform_base10k_df_refine10k=/data/mseizde/com4d/outputs/ckpts/deform_base10k_df_refine10k/checkpoints/010000/transformer_ema" ;;
    deform_base10k_df_tripo_refine10k) echo "deform_base10k_df_tripo_refine10k=/data/mseizde/com4d/outputs/ckpts/deform_base10k_df_tripo_refine10k/checkpoints/010000/transformer_ema" ;;
    deform_base10k_matrix_teacher_refine10k) echo "deform_base10k_matrix_teacher_refine10k=/data/mseizde/com4d/outputs/ckpts/deform_base10k_matrix_teacher_refine10k/checkpoints/010000/transformer_ema" ;;
    *) return 2 ;;
  esac
}

mapfile -t SAMPLES < <(
  python - "$DATASET_ROOT/gt_raw" "$EXPECTED_FRAMES" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
count = int(sys.argv[2])
allowed = set(filter(None, __import__('os').environ.get('PHYSICS_SAMPLE_IDS', '').split(',')))
frames = [f"frame_{i:04d}.png" for i in range(count)]
for sample in sorted(root.iterdir()):
    if not sample.is_dir():
        continue
    if allowed and sample.name not in allowed:
        continue
    try:
        metadata = json.loads((sample / "physics_metadata.json").read_text())
    except (OSError, ValueError):
        continue
    names = metadata.get("render_objects", list(metadata.get("objects", {})))
    if not names:
        continue
    complete = all((sample / "render_rgb" / frame).is_file() for frame in frames)
    complete = complete and all(
        all((sample / "masks" / name / frame).is_file() for frame in frames)
        for name in names
    )
    if complete:
        print(sample.name)
PY
)

if ((${#SAMPLES[@]} == 0)); then
  echo "No complete 48-frame samples found under $DATASET_ROOT/gt_raw" >&2
  exit 1
fi

SAMPLE_ARGS=()
for sample in "${SAMPLES[@]}"; do SAMPLE_ARGS+=(--sample "$sample"); done
MODEL_ARGS=()
for model in "${models[@]}"; do MODEL_ARGS+=(--model "$(model_arg "$model")"); done

echo "Complete samples: ${#SAMPLES[@]} under $DATASET_ROOT"
echo "Prediction GPUs: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; local ids=$GPU_IDS; workers=$PARALLEL_WORKERS"
export CUDA_VISIBLE_DEVICES

# Reuse completed model/sample predictions; infer missing work.
micromamba run -n com4d python scripts/eval/run_physics_statistical_eval.py \
  --dataset-root "$DATASET_ROOT" \
  --eval-root "$RUN_ROOT" \
  --sample-glob '*' \
  "${SAMPLE_ARGS[@]}" \
  --no-discover-prediction-models \
  "${MODEL_ARGS[@]}" \
  --only-inference \
  --reuse-predictions \
  --input-mode symlink \
  --parallel-workers "$PARALLEL_WORKERS" \
  --gpu-ids "$GPU_IDS"

prediction_complete() {
  local pred="$1" track frame_id
  shopt -s nullglob
  local tracks=("$pred"/dynamic/object_*)
  ((${#tracks[@]} > 0)) || return 1
  for frame in $(seq 0 $((EXPECTED_FRAMES - 1))); do
    printf -v frame_id '%03d' "$frame"
    [[ -s "$pred/dynamic/dynamic_scene_frame_${frame_id}.glb" ]] || return 1
  done
  for track in "${tracks[@]}"; do
    [[ -d "$track" ]] || continue
    for frame in $(seq 0 $((EXPECTED_FRAMES - 1))); do
      printf -v frame_id '%03d' "$frame"
      [[ -s "$track/frame_${frame_id}.glb" ]] || return 1
    done
  done
}

# The runner's reuse check recognizes an existing reconstruction export. Check
# frame files ourselves and force only any model/sample pair left incomplete.
for sample in "${SAMPLES[@]}"; do
  for model in "${models[@]}"; do
    pred="$RUN_ROOT/predictions/$sample/$model"
    if ! prediction_complete "$pred"; then
      echo "Repairing incomplete prediction: $sample/$model"
      micromamba run -n com4d python scripts/eval/run_physics_statistical_eval.py \
        --dataset-root "$DATASET_ROOT" --eval-root "$RUN_ROOT" \
        --sample-glob '*' --sample "$sample" --no-discover-prediction-models \
        --model "$(model_arg "$model")" --only-inference --force \
        --input-mode symlink --parallel-workers 1 --gpu-ids "${GPU_IDS%%,*}"
    fi
  done
done

fit_complete() {
  python - "$1" <<'PY'
import json, math, sys
from pathlib import Path
try:
    d=json.loads(Path(sys.argv[1]).read_text())
    for key in ('prediction_transform','ground_truth_transform'):
        m=d[key]
        if len(m)!=4 or any(len(row)!=4 for row in m): raise ValueError(key)
        if any(not math.isfinite(float(v)) for row in m for v in row): raise ValueError(key)
except (OSError, ValueError, KeyError, TypeError):
    raise SystemExit(1)
PY
}

metrics_complete() {
  python - "$1" "$2" "$3" <<'PY'
import csv, math, sys
from pathlib import Path
recon, trajectory, expected_gt = map(Path, sys.argv[1:])
def row(path):
    try:
        with path.open(newline='') as f:
            return next(csv.DictReader(f))
    except (OSError, StopIteration):
        return None
r = row(recon)
t = row(trajectory)
keys = ('scene_aligned_chamfer_distance_mean', 'scene_aligned_f_score_mean', 'scene_aligned_voxel_iou_mean')
try:
    r_ok = r is not None and int(r.get('num_scene_pairs', '0')) > 0 and all(math.isfinite(float(r[k])) for k in keys)
    t_ok = (
        t is not None
        and math.isfinite(float(t['trajectory_discrete_frechet_aligned_mean']))
        and Path(t['gt_glb_dir']).resolve() == expected_gt.resolve()
    )
except (KeyError, TypeError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if r_ok and t_ok else 1)
PY
}

for sample in "${SAMPLES[@]}"; do
  RAW="$DATASET_ROOT/gt_raw/$sample"
  GT="$DATASET_ROOT/geometry_gt_tracks/$sample"
  metadata="$RAW/physics_metadata.json"

  # Export dynamic GT tracks if any object/frame is missing.
  if ! micromamba run -n "$ENV_NAME" python "$PREPARE_GT" \
      --metadata "$metadata" --gt-tracks "$GT" --output-dir /tmp/unused \
      --frames "$EXPECTED_FRAMES" --check-tracks-only >/dev/null 2>&1; then
    echo "Exporting missing dynamic GT tracks for $sample"
    micromamba run -n com4d "$BLENDER" \
      --background --threads 1 "$BLEND" \
      --python "$RENDERER" -- \
      --base-dir "$RAW" \
      --frame-glb-root "$GT" \
      --skip-rgb --skip-masks --skip-transforms --skip-canonical-meshes \
      --skip-camera-metadata --engine BLENDER_EEVEE --samples 1
  fi
  micromamba run -n "$ENV_NAME" python "$PREPARE_GT" \
    --metadata "$metadata" --gt-tracks "$GT" --output-dir /tmp/unused \
    --frames "$EXPECTED_FRAMES" --check-tracks-only >/dev/null

  raw_gt_scenes="$RUN_ROOT/geometry_gt_dynamic_scenes/$sample"
  raw_gt_complete=1
  for frame in $(seq 0 $((EXPECTED_FRAMES - 1))); do
    printf -v frame_id '%04d' "$frame"
    [[ -s "$raw_gt_scenes/frame_${frame_id}.glb" ]] || { raw_gt_complete=0; break; }
  done
  if (( raw_gt_complete == 0 )); then
    micromamba run -n "$ENV_NAME" python "$PREPARE_GT" \
      --metadata "$metadata" --gt-tracks "$GT" --output-dir "$raw_gt_scenes" \
      --frames "$EXPECTED_FRAMES"
  fi

  for model in "${models[@]}"; do
    pred="$RUN_ROOT/predictions/$sample/$model"
    if ! prediction_complete "$pred"; then
      echo "Skipping alignment/metrics; prediction tracks are incomplete: $sample/$model"
      continue
    fi

    overlay_root="$RUN_ROOT/native_coordinate_overlays/$sample/$model"
    fit_dir="$overlay_root/first_frame_auto_y_scale_translation_icp_largest_component"
    fit_gif="$fit_dir/human_surface_overlay_rotating.gif"
    fit_json="$fit_dir/human_surface_overlay_rotating.transforms.json"
    if ! fit_complete "$fit_json"; then
      echo "Fitting first frame: $sample/$model"
      micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
        --pred-dir "$pred" --gt-dir "$GT" --pred-track all --gt-track all \
        --no-alignment --normalize-from-first-gt-frame --height-axis y --scale-multiplier 1.0 \
        --fit-prediction-component largest --output "$fit_gif" \
        --view-step-degrees 360 --hold-ms 660 --tick-step-m 0.2 \
        --title-prefix "First usable prediction frame; automatic Y-scale; per-track largest components; global ICP"
    fi
    [[ -s "$fit_json" ]] || { echo "Missing fit sidecar: $fit_json" >&2; exit 1; }

    out="$RUN_ROOT/metrics_first_frame_fit/$sample/$model"
    recon_summary="$out/reconstruction/summary.csv"
    traj_summary="$out/trajectory/summary.csv"
    if metrics_complete "$recon_summary" "$traj_summary" "$raw_gt_scenes"; then
      echo "Metrics already complete: $sample/$model"
      continue
    fi

    if ! python - "$recon_summary" <<'PY'
import csv, math, sys
from pathlib import Path
p=Path(sys.argv[1])
try:
    with p.open(newline='') as f: r=next(csv.DictReader(f))
    ok=int(r.get('num_scene_pairs','0'))>0 and all(math.isfinite(float(r[k])) for k in ('scene_aligned_chamfer_distance_mean','scene_aligned_f_score_mean','scene_aligned_voxel_iou_mean'))
except (OSError, StopIteration, KeyError, TypeError, ValueError): ok=False
raise SystemExit(0 if ok else 1)
PY
    then
      echo "Computing reconstruction metrics: $sample/$model"
      micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
        --pred-dir "$pred" --gt-dir "$raw_gt_scenes" --output-dir "$out/reconstruction" \
        --pred-scene-glob 'dynamic/dynamic_scene_frame_*.glb' --gt-scene-glob 'frame_*.glb' \
        --skip-object-level --fixed-fit-transforms-json "$fit_json" --skip-raw-metrics \
        --core-metrics-only --num-samples 10000 --threshold 0.1 --metric l2 \
        --iou-num-grids 64 --iou-scale 2.0
    fi

    if ! python - "$traj_summary" "$raw_gt_scenes" <<'PY'
import csv, math, sys
from pathlib import Path
p=Path(sys.argv[1]); expected_gt=Path(sys.argv[2]).resolve()
try:
    with p.open(newline='') as f: r=next(csv.DictReader(f))
    ok=(
        math.isfinite(float(r['trajectory_discrete_frechet_aligned_mean']))
        and Path(r['gt_glb_dir']).resolve() == expected_gt
    )
except (OSError, StopIteration, KeyError, TypeError, ValueError): ok=False
raise SystemExit(0 if ok else 1)
PY
    then
      echo "Computing Fréchet metric: $sample/$model"
      micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_physics.py \
        --inference-dir "$pred" --gt-glb-dir "$raw_gt_scenes" --output-dir "$out/trajectory" \
        --trajectory-transform-json "$fit_json" --gt-frame-offset 0 \
        --up-axis y --metadata-up-axis y --alignment-up-axis y \
        --com-method vertex_centroid --trajectory-only
    fi
  done
done

echo "Pipeline complete for $DATASET_ROOT"
