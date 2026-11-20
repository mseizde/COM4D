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
# Separate tree: never reuses or overwrites inference_4models or its metrics.
RUN_ROOT="$DATASET_ROOT/inference_4models_static_context"
BLENDER=/data/mseizde/com4d/tools/blender-3.6.5-linux-x64/blender
BLEND=datasets/synthetic/physics/physics_scene.blend
RENDERER=datasets/synthetic/physics/render_physics_outputs.py
PREPARE_GT=scripts/eval/prepare_physics_dynamic_gt_scenes.py
ENV_NAME=com4d-render
EXPECTED_FRAMES=48

cd "$REPO"
export PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless
export CUDA_VISIBLE_DEVICES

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

# Include only complete samples with at least one non-floor static object.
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
    objects = metadata.get("objects", {})
    render_objects = metadata.get("render_objects", list(objects))
    static_names = [
        name for name in render_objects
        if name != "floor" and name in objects and isinstance(objects[name], dict)
        and not bool(objects[name].get("dynamic", str(name).startswith("ball_")))
    ]
    if not static_names:
        continue
    complete = all((sample / "render_rgb" / frame).is_file() for frame in frames)
    complete = complete and all(
        all((sample / "masks" / name / frame).is_file() for frame in frames)
        for name in render_objects
    )
    if complete:
        print(f"{sample.name}\t{len(static_names)}")
PY
)

if ((${#SAMPLES[@]} == 0)); then
  echo "No complete requested samples with non-floor static context under $DATASET_ROOT/gt_raw; skipping static-context evaluation"
  exit 0
fi

echo "Static-context samples: ${#SAMPLES[@]} under $DATASET_ROOT"
echo "Isolated run root: $RUN_ROOT"
echo "Prediction GPUs: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; local ids=$GPU_IDS; workers=$PARALLEL_WORKERS"

prediction_complete() {
  local pred="$1" track frame_path track_count usable_frames=0
  shopt -s nullglob
  local tracks=("$pred"/dynamic/object_*)
  ((${#tracks[@]} > 0)) || return 1
  for track in "${tracks[@]}"; do
    [[ -d "$track" ]] || continue
    local track_frames=("$track"/frame_*.glb)
    track_count=0
    for frame_path in "${track_frames[@]}"; do
      [[ -s "$frame_path" ]] && ((track_count += 1))
    done
    (( track_count > usable_frames )) && usable_frames=$track_count
  done
  # A few failed/empty frames are expected; the metric helpers use the
  # remaining valid frames. Require enough observations to fit/evaluate.
  (( usable_frames >= 3 ))
}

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
        with path.open(newline='') as f: return next(csv.DictReader(f))
    except (OSError, StopIteration): return None
r, t = row(recon), row(trajectory)
keys=('scene_aligned_chamfer_distance_mean','scene_aligned_f_score_mean','scene_aligned_voxel_iou_mean')
try:
    ok=(r is not None and int(r.get('num_scene_pairs','0'))>0
        and all(math.isfinite(float(r[k])) for k in keys)
        and t is not None and math.isfinite(float(t['trajectory_discrete_frechet_aligned_mean']))
        and Path(t['gt_glb_dir']).resolve()==expected_gt.resolve())
except (KeyError, TypeError, ValueError): ok=False
raise SystemExit(0 if ok else 1)
PY
}

static_metrics_complete() {
  python - "$1" "$2" <<'PY'
import csv, math, sys
from pathlib import Path
path, expected = Path(sys.argv[1]), int(sys.argv[2])
try:
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    keys = ('scene_aligned_voxel_iou_mean', 'scene_aligned_chamfer_distance_mean', 'scene_aligned_f_score_mean')
    ok = len(rows) <= expected and all(math.isfinite(float(row[k])) for row in rows for k in keys)
except (OSError, KeyError, TypeError, ValueError):
    ok = False
raise SystemExit(0 if ok else 1)
PY
}

write_static_metric_summary() {
  python - "$1" "$2" <<'PY'
import csv, json, sys
from pathlib import Path
out_dir, mapping_path = Path(sys.argv[1]), Path(sys.argv[2])
objects = json.loads(mapping_path.read_text())
fields = ('scene_aligned_voxel_iou_mean', 'scene_aligned_chamfer_distance_mean', 'scene_aligned_f_score_mean')
rows = []
out_dir.mkdir(parents=True, exist_ok=True)
for object_id, object_name in objects.items():
    path = out_dir / object_id / 'summary.csv'
    if not path.is_file():
        print(f'Skipping unavailable static metric row: {object_id} ({object_name})')
        continue
    try:
        with path.open(newline='') as f:
            row = next(csv.DictReader(f))
    except (OSError, StopIteration):
        print(f'Skipping empty static metric row: {object_id} ({object_name})')
        continue
    rows.append({'object_id': object_id, 'object_name': object_name, **{key: row[key] for key in fields}})
target = out_dir / 'summary.csv'
with target.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=('object_id', 'object_name', *fields))
    writer.writeheader()
    writer.writerows(rows)
print(f'Wrote separate per-object static metrics to {target}')
PY
}

SAMPLE_ARGS=()
for record in "${SAMPLES[@]}"; do
  IFS=$'\t' read -r sample _ <<< "$record"
  SAMPLE_ARGS+=(--sample "$sample")
done
MODEL_ARGS=()
for model in "${models[@]}"; do MODEL_ARGS+=(--model "$(model_arg "$model")"); done

echo "Running static-context inference for ${#SAMPLES[@]} samples with up to $PARALLEL_WORKERS workers"
micromamba run -n com4d python scripts/eval/run_physics_statistical_eval.py \
  --dataset-root "$DATASET_ROOT" --eval-root "$RUN_ROOT" --sample-glob '*' \
  --no-discover-prediction-models "${MODEL_ARGS[@]}" "${SAMPLE_ARGS[@]}" \
  --scene-num-parts-from-masks --only-inference --reuse-predictions \
  --input-mode symlink --parallel-workers "$PARALLEL_WORKERS" --gpu-ids "$GPU_IDS"

for record in "${SAMPLES[@]}"; do
  IFS=$'\t' read -r sample static_count <<< "$record"
  # Repair incomplete exports without touching the original inference_4models tree.
  for model in "${models[@]}"; do
    pred="$RUN_ROOT/predictions/$sample/$model"
    if ! prediction_complete "$pred"; then
      echo "Repairing incomplete static-context prediction: $sample/$model"
      if ! micromamba run -n com4d python scripts/eval/run_physics_statistical_eval.py \
        --dataset-root "$DATASET_ROOT" --eval-root "$RUN_ROOT" --sample-glob '*' --sample "$sample" \
        --no-discover-prediction-models --model "$(model_arg "$model")" \
        --scene-num-parts "$static_count" --only-inference --force \
        --input-mode symlink --parallel-workers 1 --gpu-ids "${GPU_IDS%%,*}"; then
        echo "Inference failed for $sample/$model; continuing with remaining models and samples"
      fi
    fi
  done

  RAW="$DATASET_ROOT/gt_raw/$sample"
  GT="$DATASET_ROOT/geometry_gt_tracks/$sample"
  metadata="$RAW/physics_metadata.json"
  if ! micromamba run -n "$ENV_NAME" python "$PREPARE_GT" \
      --metadata "$metadata" --gt-tracks "$GT" --output-dir /tmp/unused \
      --frames "$EXPECTED_FRAMES" --check-tracks-only >/dev/null 2>&1; then
    echo "Exporting missing dynamic GT tracks for $sample"
    micromamba run -n com4d "$BLENDER" --background --threads 1 "$BLEND" \
      --python "$RENDERER" -- --base-dir "$RAW" --frame-glb-root "$GT" \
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
      --metadata "$metadata" --gt-tracks "$GT" --output-dir "$raw_gt_scenes" --frames "$EXPECTED_FRAMES"
  fi

  static_gt="$RUN_ROOT/geometry_gt_static_objects/$sample"
  micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_static_metric_inputs.py \
    --metadata "$metadata" --gt-output-dir "$static_gt"

  for model in "${models[@]}"; do
    pred="$RUN_ROOT/predictions/$sample/$model"
    if ! prediction_complete "$pred"; then
      echo "Skipping alignment/metrics; prediction tracks incomplete: $sample/$model"
      continue
    fi

    overlay_root="$RUN_ROOT/native_coordinate_overlays/$sample/$model"
    fit_dir="$overlay_root/first_frame_auto_y_scale_translation_icp_largest_component"
    fit_gif="$fit_dir/human_surface_overlay_rotating.gif"
    fit_json="$fit_dir/human_surface_overlay_rotating.transforms.json"
    if ! fit_complete "$fit_json"; then
      echo "Fitting first frame: $sample/$model"
      if ! micromamba run -n "$ENV_NAME" python scripts/eval/render_rotating_gt_overlay.py \
        --pred-dir "$pred" --gt-dir "$GT" --pred-track all --gt-track all \
        --no-alignment --normalize-from-first-gt-frame --height-axis y --scale-multiplier 1.0 \
        --fit-prediction-component largest --output "$fit_gif" \
        --view-step-degrees 360 --hold-ms 660 --tick-step-m 0.2 \
        --title-prefix "First usable prediction frame; automatic Y-scale; per-track largest components; global ICP"; then
        echo "Skipping metrics for $sample/$model: first-frame alignment could not be fitted"
        continue
      fi
    fi
    if [[ ! -s "$fit_json" ]]; then
      echo "Skipping metrics for $sample/$model: missing fit sidecar $fit_json"
      continue
    fi

    out="$RUN_ROOT/metrics_first_frame_fit/$sample/$model"
    recon_summary="$out/reconstruction/summary.csv"
    traj_summary="$out/trajectory/summary.csv"
    if metrics_complete "$recon_summary" "$traj_summary" "$raw_gt_scenes"; then
      echo "Dynamic metrics already complete: $sample/$model"
    else
      # The exported dynamic_scene_frame includes static reconstructions. Build a
      # dynamic-only view for the existing dynamic-only GT metric protocol.
      metric_pred="$RUN_ROOT/metrics_dynamic_prediction_views/$sample/$model"
      if ! micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_dynamic_prediction_scenes.py \
        --prediction-dir "$pred" --output-dir "$metric_pred" --frames "$EXPECTED_FRAMES"; then
        echo "Skipping reconstruction metrics for $sample/$model: no usable dynamic frames"
        continue
      fi

      echo "Computing dynamic reconstruction metrics: $sample/$model"
      if ! micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
        --pred-dir "$metric_pred" --gt-dir "$raw_gt_scenes" --output-dir "$out/reconstruction" \
        --pred-scene-glob 'dynamic/dynamic_scene_frame_*.glb' --gt-scene-glob 'frame_*.glb' \
        --skip-object-level --fixed-fit-transforms-json "$fit_json" --skip-raw-metrics \
        --core-metrics-only --num-samples 10000 --threshold 0.1 --metric l2 \
        --iou-num-grids 64 --iou-scale 2.0; then
        echo "Warning: reconstruction metrics failed for $sample/$model; continuing"
      fi

      echo "Computing dynamic Fréchet metric: $sample/$model"
      if ! micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_physics.py \
        --inference-dir "$pred" --gt-glb-dir "$raw_gt_scenes" --output-dir "$out/trajectory" \
        --trajectory-transform-json "$fit_json" --gt-frame-offset 0 \
        --up-axis y --metadata-up-axis y --alignment-up-axis y \
        --com-method vertex_centroid --trajectory-only; then
        echo "Warning: Fréchet metric failed for $sample/$model; continuing"
      fi
    fi

    static_pred="$RUN_ROOT/metrics_static_prediction_views/$sample/$model"
    if ! micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_static_metric_inputs.py \
      --metadata "$metadata" --gt-output-dir "$static_gt" \
      --prediction-dir "$pred" --prediction-output-dir "$static_pred"; then
      echo "Warning: static mesh preparation failed for $sample/$model; continuing"
      continue
    fi
    static_summary="$out/static_geometry/summary.csv"
    if ! static_metrics_complete "$static_summary" "$static_count"; then
      static_objects_json="$static_pred/objects.json"
      for index in $(seq 0 $((static_count - 1))); do
        printf -v object_id 'object_%03d' "$index"
        object_pred="$static_pred/$object_id"
        object_gt="$static_gt/$object_id"
        object_out="$out/static_geometry/$object_id"
        echo "Computing static geometry metrics: $sample/$model/$object_id"
        if ! micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
          --pred-dir "$object_pred" --gt-dir "$object_gt" --output-dir "$object_out" \
          --pred-scene-glob 'frame_*.glb' --gt-scene-glob 'frame_*.glb' \
          --skip-object-level --fixed-fit-transforms-json "$fit_json" --skip-raw-metrics \
          --core-metrics-only --num-samples 10000 --threshold 0.1 --metric l2 \
          --iou-num-grids 64 --iou-scale 2.0; then
          echo "Warning: static object metrics failed for $sample/$model/$object_id; continuing"
        fi
      done
      write_static_metric_summary "$out/static_geometry" "$static_objects_json"
    else
      echo "Static geometry metrics already complete: $sample/$model"
    fi
  done
done

# Convenient combined report; the per-sample/per-model rows stay in their own
# static_geometry/summary.csv files as well.
python - "$RUN_ROOT/metrics_first_frame_fit" <<'PY'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1])
fields = ('sample', 'model', 'object_id', 'object_name', 'scene_aligned_voxel_iou_mean',
          'scene_aligned_chamfer_distance_mean', 'scene_aligned_f_score_mean')
target = root / 'static_geometry_summary.csv'
rows = []
for sample_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    for model_dir in sorted(p for p in sample_dir.iterdir() if p.is_dir()):
        path = model_dir / 'static_geometry' / 'summary.csv'
        if not path.is_file(): continue
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                rows.append({'sample': sample_dir.name, 'model': model_dir.name, **row})
with target.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(f'Wrote static geometry aggregate: {target} ({len(rows)} object/model rows)')
PY

echo "Static-context pipeline complete. Results are isolated under $RUN_ROOT"
echo "Dynamic reconstruction and trajectory metrics are under $RUN_ROOT/metrics_first_frame_fit/<sample>/<model>/reconstruction and trajectory."
echo "Separate static-object metrics (voxel IoU, Chamfer distance, F-score only) are under $RUN_ROOT/metrics_first_frame_fit/<sample>/<model>/static_geometry/summary.csv."
echo "Aggregate static-object report: $RUN_ROOT/metrics_first_frame_fit/static_geometry_summary.csv"
echo "Dynamic metrics show how static context affects motion reconstruction; separate static metrics show whether the context geometry was recovered."
