#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

if (($# < 1)); then
  echo "Usage: $0 DATASET_ROOT [DATASET_ROOT ...]" >&2
  exit 2
fi

REPO=/data/mseizde/com4d/COM4D
ENV_NAME=com4d-render
NFRAMES=48
if [[ -n "${PHYSICS_CHECKPOINT:-}" ]]; then
  MODELS=("${PHYSICS_MODEL_TAG:-custom_checkpoint}")
else
  MODELS=(baseline deform_base10k_df_refine10k deform_base10k_df_tripo_refine10k deform_base10k_matrix_teacher_refine10k)
fi
CONTEXT_MODE="${PHYSICS_YAW_CONTEXT_MODE:-auto}"
case "$CONTEXT_MODE" in auto|standard|static) ;; *) echo "Invalid PHYSICS_YAW_CONTEXT_MODE: $CONTEXT_MODE" >&2; exit 2 ;; esac
cd "$REPO"

complete_prediction() {
  local pred="$1" track track_frames=() usable_frames=0
  [[ -d "$pred/dynamic" ]] || return 1
  tracks=("$pred"/dynamic/object_*)
  ((${#tracks[@]})) || return 1
  for track in "${tracks[@]}"; do
    [[ -d "$track" ]] || continue
    track_frames=("$track"/frame_*.glb)
    ((${#track_frames[@]} > usable_frames)) && usable_frames=${#track_frames[@]}
  done
  # Per-frame reconstruction failures are skipped; keep the run if there are
  # enough observations left for a trajectory fit and metrics.
  (( usable_frames >= 3 ))
}

reconstruction_metrics_complete() {
  python - "$1" <<'PY'
import csv, math, sys
from pathlib import Path
try:
    with Path(sys.argv[1]).open(newline='') as handle:
        row = next(csv.DictReader(handle))
    fields = (
        'scene_aligned_chamfer_distance_mean',
        'scene_aligned_f_score_mean',
        'scene_aligned_voxel_iou_mean',
    )
    ok = int(row.get('num_scene_pairs', '0')) > 0 and all(
        math.isfinite(float(row[key])) for key in fields
    )
except (OSError, StopIteration, KeyError, TypeError, ValueError):
    ok = False
raise SystemExit(0 if ok else 1)
PY
}

for DATASET_ROOT in "$@"; do
  DATASET_ROOT="${DATASET_ROOT%/}"
  RAW_ROOT="$DATASET_ROOT/gt_raw"
  TRACK_ROOT="$DATASET_ROOT/geometry_gt_tracks"
  STANDARD="$DATASET_ROOT/inference_4models/predictions"
  WITH_CONTEXT="$DATASET_ROOT/inference_4models_static_context/predictions"
  EVAL="$DATASET_ROOT/metrics_all_frame_yaw_umeyama_$CONTEXT_MODE"
  [[ -d "$RAW_ROOT" ]] || { echo "Missing $RAW_ROOT" >&2; exit 1; }
  mkdir -p "$EVAL"
  echo "Dataset: $DATASET_ROOT; separate results: $EVAL"

  for RAW in "$RAW_ROOT"/*; do
    [[ -d "$RAW" && -s "$RAW/physics_metadata.json" ]] || continue
    sample="${RAW##*/}"
    allowed="${PHYSICS_SAMPLE_IDS:-}"
    if [[ -n "$allowed" && ",$allowed," != *",$sample,"* ]]; then continue; fi
    metadata="$RAW/physics_metadata.json"
    static_count=$(python - "$metadata" <<'PY'
import json, sys
m=json.loads(open(sys.argv[1]).read()); objects=m.get('objects', {})
order=m.get('render_objects', list(objects))
print(sum(n != 'floor' and n in objects and isinstance(objects[n], dict)
          and not bool(objects[n].get('dynamic', str(n).startswith('ball_'))) for n in order))
PY
)
    if [[ "$CONTEXT_MODE" == static ]]; then
      (( static_count )) || continue
      source="$WITH_CONTEXT/$sample"
    elif [[ "$CONTEXT_MODE" == standard ]]; then
      source="$STANDARD/$sample"
    elif (( static_count )); then source="$WITH_CONTEXT/$sample"; else source="$STANDARD/$sample"; fi
    if [[ ! -d "$source" ]]; then echo "Skip $sample: missing predictions ($source)"; continue; fi

    gt_tracks="$TRACK_ROOT/$sample"
    gt_scenes="$EVAL/ground_truth_dynamic_scenes/$sample"
    if ! micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_dynamic_gt_scenes.py \
      --metadata "$metadata" --gt-tracks "$gt_tracks" --output-dir /tmp/unused \
      --frames "$NFRAMES" --check-tracks-only >/dev/null 2>&1; then
      echo "Skip $sample: incomplete GT tracks ($gt_tracks)"; continue
    fi
    complete_gt=1
    for frame in $(seq 0 $((NFRAMES - 1))); do
      printf -v id '%04d' "$frame"
      [[ -s "$gt_scenes/frame_${id}.glb" ]] || { complete_gt=0; break; }
    done
    if (( ! complete_gt )); then
      micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_dynamic_gt_scenes.py \
        --metadata "$metadata" --gt-tracks "$gt_tracks" --output-dir "$gt_scenes" --frames "$NFRAMES"
    fi

    static_gt="$EVAL/ground_truth_static_objects/$sample"
    if (( static_count )) && [[ ! -s "$static_gt/objects.json" ]]; then
      micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_static_metric_inputs.py \
        --metadata "$metadata" --gt-output-dir "$static_gt"
    fi

    for model in "${MODELS[@]}"; do
      pred="$source/$model"
      if ! complete_prediction "$pred"; then echo "Skip $sample/$model: incomplete prediction"; continue; fi
      out="$EVAL/$sample/$model"
      traj="$out/trajectory"
      fit="$traj/reconstruction_fit.json"
      recon_summary="$out/dynamic_reconstruction/summary.csv"

      if [[ ! -s "$traj/summary.csv" || ! -s "$fit" ]]; then
        echo "[$sample/$model] All-frame yaw-constrained Umeyama + Fréchet"
        if ! micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_physics.py \
          --inference-dir "$pred" --gt-glb-dir "$gt_scenes" --output-dir "$traj" \
          --trajectory-alignment yaw_similarity --up-axis y --metadata-up-axis y \
          --alignment-up-axis y --com-method vertex_centroid --trajectory-only; then
          echo "Skip $sample/$model: trajectory metrics could not use the remaining prediction frames"
          continue
        fi
        if ! python - "$traj/metrics.json" "$fit" <<'PY'
import json, math, sys
from pathlib import Path
import numpy as np
data=json.loads(Path(sys.argv[1]).read_text()); s=data.get('summary', data)
scale=float(s['trajectory_alignment_scale'])
r=np.asarray(s['trajectory_alignment_rotation'], dtype=np.float64)
t=np.asarray([s[f'trajectory_alignment_translation_{a}'] for a in 'xyz'], dtype=np.float64)
if not math.isfinite(scale) or scale <= 0 or r.shape != (3,3) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all():
    raise SystemExit('Invalid all-frame yaw fit')
m=np.eye(4); m[:3,:3]=scale*r; m[:3,3]=t
Path(sys.argv[2]).write_text(json.dumps({'prediction_transform':m.tolist(), 'ground_truth_transform':np.eye(4).tolist()}, indent=2)+'\n')
PY
        then
          echo "Skip $sample/$model: no valid all-frame yaw fit was produced"
          continue
        fi
      fi

      if ! reconstruction_metrics_complete "$recon_summary"; then
        pred_dynamic="$EVAL/prediction_dynamic_scenes/$sample/$model"
        if ! micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_dynamic_prediction_scenes.py \
          --prediction-dir "$pred" --output-dir "$pred_dynamic" --frames "$NFRAMES"; then
          echo "Skip $sample/$model: no usable dynamic prediction frames"
          continue
        fi
        echo "[$sample/$model] All-frame dynamic CD, F-score, IoU"
        if ! micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
          --pred-dir "$pred_dynamic" --gt-dir "$gt_scenes" --output-dir "$out/dynamic_reconstruction" \
          --pred-scene-glob 'dynamic/dynamic_scene_frame_*.glb' --gt-scene-glob 'frame_*.glb' \
          --skip-object-level --fixed-fit-transforms-json "$fit" --skip-raw-metrics \
          --core-metrics-only --num-samples 10000 --threshold 0.1 --metric l2 --iou-num-grids 64 --iou-scale 2.0; then
          echo "Skip remaining metrics for $sample/$model: no usable reconstruction frame pairs"
          continue
        fi
      fi

      if (( static_count )); then
        static_pred="$EVAL/prediction_static_objects/$sample/$model"
        if [[ ! -s "$static_pred/objects.json" ]]; then
          if ! micromamba run -n "$ENV_NAME" python scripts/eval/prepare_physics_static_metric_inputs.py \
            --metadata "$metadata" --gt-output-dir "$static_gt" --prediction-dir "$pred" \
            --prediction-output-dir "$static_pred"; then
            echo "Warning: static objects unavailable for $sample/$model; skipping static metrics"
            continue
          fi
        fi
        summary="$out/static_geometry/summary.csv"
        if [[ ! -s "$summary" ]]; then
          mkdir -p "$out/static_geometry"
          python - "$static_pred/objects.json" <<'PY' | while IFS=$'\t' read -r object_id name; do
import json, sys
from pathlib import Path
for k,v in json.loads(Path(sys.argv[1]).read_text()).items(): print(f'{k}\t{v}')
PY
            echo "[$sample/$model/$object_id] Static CD, F-score, IoU"
            if ! micromamba run -n "$ENV_NAME" python scripts/eval/evaluate_reconstruction.py \
              --pred-dir "$static_pred/$object_id" --gt-dir "$static_gt/$object_id" \
              --output-dir "$out/static_geometry/$object_id" --pred-scene-glob 'frame_*.glb' \
              --gt-scene-glob 'frame_*.glb' --skip-object-level \
              --fixed-fit-transforms-json "$fit" --skip-raw-metrics --core-metrics-only \
              --num-samples 10000 --threshold 0.1 --metric l2 --iou-num-grids 64 --iou-scale 2.0; then
              echo "Warning: skipping unusable static object $sample/$model/$object_id"
            fi
          done
          python - "$out/static_geometry" "$static_pred/objects.json" <<'PY'
import csv, json, sys
from pathlib import Path
root, mapping=Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
keys=('scene_aligned_voxel_iou_mean','scene_aligned_chamfer_distance_mean','scene_aligned_f_score_mean')
rows=[]
for oid,name in mapping.items():
    path=root/oid/'summary.csv'
    if not path.is_file(): continue
    try:
        with path.open(newline='') as f: r=next(csv.DictReader(f))
    except StopIteration:
        continue
    rows.append({'object_id':oid,'object_name':name,**{k:r[k] for k in keys}})
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=('object_id','object_name',*keys)); w.writeheader(); w.writerows(rows)
PY
        fi
      fi
    done
  done
  python - "$EVAL" <<'PY'
import csv, sys
from pathlib import Path
root=Path(sys.argv[1])
helper_dirs={'ground_truth_dynamic_scenes','ground_truth_static_objects','prediction_dynamic_scenes','prediction_static_objects'}
fields=('sample','model','level','object_id','object_name','scene_aligned_voxel_iou_mean',
        'scene_aligned_chamfer_distance_mean','scene_aligned_f_score_mean','trajectory_discrete_frechet_aligned_mean')
rows=[]
for sample in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in helper_dirs):
    for model in sorted(p for p in sample.iterdir() if p.is_dir()):
        recon=model/'dynamic_reconstruction'/'summary.csv'; traj=model/'trajectory'/'summary.csv'
        if not recon.is_file() or not traj.is_file(): continue
        with recon.open(newline='') as f: r=next(csv.DictReader(f))
        with traj.open(newline='') as f: t=next(csv.DictReader(f))
        rows.append({'sample':sample.name,'model':model.name,'level':'dynamic_scene','object_id':'','object_name':'',
            'scene_aligned_voxel_iou_mean':r.get('scene_aligned_voxel_iou_mean'),
            'scene_aligned_chamfer_distance_mean':r.get('scene_aligned_chamfer_distance_mean'),
            'scene_aligned_f_score_mean':r.get('scene_aligned_f_score_mean'),
            'trajectory_discrete_frechet_aligned_mean':t.get('trajectory_discrete_frechet_aligned_mean')})
        static=model/'static_geometry'/'summary.csv'
        if static.is_file():
            with static.open(newline='') as f:
                for s in csv.DictReader(f):
                    rows.append({'sample':sample.name,'model':model.name,'level':'static_object',
                        'object_id':s.get('object_id'),'object_name':s.get('object_name'),
                        'scene_aligned_voxel_iou_mean':s.get('scene_aligned_voxel_iou_mean'),
                        'scene_aligned_chamfer_distance_mean':s.get('scene_aligned_chamfer_distance_mean'),
                        'scene_aligned_f_score_mean':s.get('scene_aligned_f_score_mean'),
                        'trajectory_discrete_frechet_aligned_mean':''})
with (root/'aggregate_metrics.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
print(f'Wrote {len(rows)} aggregate rows to {root/"aggregate_metrics.csv"}')
PY
done

echo "All-frame yaw trajectory evaluation complete; existing inference and metrics were not modified."
