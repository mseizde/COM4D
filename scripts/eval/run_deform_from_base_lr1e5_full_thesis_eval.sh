#!/usr/bin/env bash
set -euo pipefail

REPO=/data/mseizde/com4d/COM4D
MODEL_TAG=deform_from_base_lr1e5
CHECKPOINT=/mnt/mocap_b/work/com4d/outputs/ckpts/deform_from_base_lr1e5/checkpoints/010000/transformer_ema
THESIS_EVAL_ROOT=/mnt/mocap_b/work/com4d/outputs/thesis_eval
THREE_D_FRONT_ROOT="$THESIS_EVAL_ROOT/3dfront_midi_holdout"
LOG_DIR=/tmp/deform_from_base_lr1e5_full_thesis_eval

cd "$REPO"
[[ -d "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ -s dataset_json/3dfront_midi_test_holdout_no_train_overlap.json ]] || {
  echo "Missing MIDI 3D-FRONT holdout manifest" >&2
  exit 1
}
mkdir -p "$LOG_DIR" "$THREE_D_FRONT_ROOT"

echo "=== Physics first-frame, static-context, and yaw evaluations ==="
physics_outputs_complete() {
  python - "$THESIS_EVAL_ROOT" "$MODEL_TAG" "$REPO/scripts/eval/run_physics_deform_from_base_lr1e5_targeted.sh" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path

eval_root, model, runner = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
text = runner.read_text()

def sample_ids(name):
    match = re.search(rf'^{name}=(.*)$', text, re.MULTILINE)
    if not match:
        raise ValueError(f'Missing {name} in {runner}')
    return [sample for sample in match.group(1).split(',') if sample]

def has_csv_row(path):
    try:
        with path.open(newline='') as handle:
            return next(csv.DictReader(handle), None) is not None
    except OSError:
        return False

def uses_static_context(root, sample):
    metadata = json.loads((root / 'gt_raw' / sample / 'physics_metadata.json').read_text())
    objects = metadata.get('objects', {})
    order = metadata.get('render_objects', list(objects))
    return any(
        name != 'floor' and name in objects and isinstance(objects[name], dict)
        and not bool(objects[name].get('dynamic', str(name).startswith('ball_')))
        for name in order
    )

def yaw_attempt_complete(yaw_root, sample):
    result = yaw_root / sample / model
    trajectory = result / 'trajectory'
    if not has_csv_row(trajectory / 'summary.csv') or not (trajectory / 'metrics.json').is_file():
        return False
    try:
        payload = json.loads((trajectory / 'metrics.json').read_text())
        summary = payload.get('summary', payload)
        scale = float(summary['trajectory_alignment_scale'])
        fit_valid = math.isfinite(scale) and scale > 0
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return not fit_valid or has_csv_row(result / 'dynamic_reconstruction' / 'summary.csv')

groups = (
    ('physics_eval', 'PHYSICS_EVAL_IDS'),
    ('physics_eval_camera_fit_v2', 'CAMERA_FIT_IDS'),
)
for dataset, ids_name in groups:
    root = eval_root / dataset
    for sample in sample_ids(ids_name):
        try:
            static = uses_static_context(root, sample)
        except (OSError, ValueError, TypeError):
            raise SystemExit(1)
        context = 'static' if static else 'standard'
        first_root = root / ('inference_4models_static_context' if static else 'inference_4models')
        first = first_root / 'metrics_first_frame_fit' / sample / model
        if not has_csv_row(first / 'reconstruction' / 'summary.csv'):
            raise SystemExit(1)
        if not has_csv_row(first / 'trajectory' / 'summary.csv'):
            raise SystemExit(1)
        yaw_root = root / f'metrics_all_frame_yaw_umeyama_{context}'
        if not yaw_attempt_complete(yaw_root, sample):
            raise SystemExit(1)
PY
}

if [[ "${SKIP_PHYSICS:-0}" == "1" ]]; then
  echo "SKIP_PHYSICS=1; skipping the Physics stage unconditionally"
elif [[ "${FORCE_PHYSICS:-0}" == "1" ]]; then
  echo "FORCE_PHYSICS=1; rerunning Physics checks and retrying incomplete metrics"
  bash scripts/eval/run_physics_deform_from_base_lr1e5_targeted.sh \
    2>&1 | tee "$LOG_DIR/physics.log"
elif physics_outputs_complete; then
  echo "Physics outputs already exist for all 63 samples; skipping the Physics stage. Set FORCE_PHYSICS=1 to rerun its checks."
else
  echo "Physics outputs are incomplete; running the targeted Physics evaluation"
  bash scripts/eval/run_physics_deform_from_base_lr1e5_targeted.sh \
    2>&1 | tee "$LOG_DIR/physics.log"
fi

echo "=== DeformingThings4D and BEHAVE evaluations ==="
bash scripts/eval/run_new_checkpoint_extended_eval.sh \
  2>&1 | tee "$LOG_DIR/deformingthings_behave.log"

echo "=== 3D-FRONT MIDI holdout prediction stage on physical GPUs 4, 5, 6, 7 ==="
CUDA_VISIBLE_DEVICES=4,5,6,7 python scripts/eval/evaluate_3dfront_checkpoints.py \
  --output-dir "$THREE_D_FRONT_ROOT" \
  --stage predict \
  --device cuda \
  --checkpoint "$MODEL_TAG=$CHECKPOINT" \
  --gpu-ids 0,1,2,3 \
  --workers-per-gpu 1 \
  --metric-protocol midi \
  --resume \
  2>&1 | tee "$LOG_DIR/3dfront_predict.log"

echo "=== 3D-FRONT MIDI holdout metrics stage on CPU ==="
python scripts/eval/evaluate_3dfront_checkpoints.py \
  --output-dir "$THREE_D_FRONT_ROOT" \
  --stage metrics \
  --device cpu \
  --checkpoint "$MODEL_TAG=$CHECKPOINT" \
  --metric-protocol midi \
  --metrics-suffix midi \
  --resume-metrics \
  2>&1 | tee "$LOG_DIR/3dfront_metrics.log"

echo "Full thesis evaluation complete for $MODEL_TAG. 3D-FRONT results are under $THREE_D_FRONT_ROOT; logs are under $LOG_DIR."
