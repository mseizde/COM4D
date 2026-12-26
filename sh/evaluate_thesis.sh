#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run selected thesis evaluation stages for a COM4D checkpoint.

Usage: bash sh/evaluate_thesis.sh [options]

Options:
  --checkpoint TAG=PATH    Transformer EMA directory (repeat the command for other checkpoints)
  --output-root DIR        Root for thesis evaluation results
  --3dfront-root DIR       Override the 3D-FRONT prediction/metrics directory
  --3dfront-manifest FILE  3D-FRONT holdout manifest
  --gpus IDS               Physical GPU IDs, comma-separated (default: EVAL_GPUS, CUDA_VISIBLE_DEVICES, or 0)
  --local-gpu-ids IDS      Process-local GPU IDs (default: 0..N-1)
  --physics-manifest FILE  Physics evaluation sample manifest
  --physics-completion-manifest FILE  Manifest for the extended physics set
  --stages LIST            Comma-separated stages (default: physics,extended,3dfront)
                           Options: physics,extended,3dfront,physics-completion,
                           behave-human-yaw,saved-fit-metrics,explosion-audit,all
  --skip-physics           Compatibility alias: omit physics
  --skip-deforming-behave  Compatibility alias: omit extended
  --skip-3dfront           Compatibility alias: omit 3D-FRONT
  -h, --help               Show this help

Environment overrides such as COM4D_REPO_ROOT, RENDER_ENV, INFERENCE_ENV,
HUMANOID_PREP, ANIMAL_PREP, and BEHAVE_ROOT are also supported.
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODEL_TAG="${MODEL_TAG:-deform_from_base_lr1e5}"
CHECKPOINT="${CHECKPOINT:-}"
THESIS_EVAL_ROOT="${THESIS_EVAL_ROOT:-$REPO/outputs/thesis_eval}"
THREE_D_FRONT_ROOT="${THREE_D_FRONT_ROOT:-}"
THREE_D_FRONT_MANIFEST="${THREE_D_FRONT_MANIFEST:-$REPO/dataset_json/3dfront_midi_test_holdout_no_train_overlap.json}"
EVAL_GPUS="${EVAL_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
EVAL_LOCAL_GPU_IDS="${EVAL_LOCAL_GPU_IDS:-}"
PHYSICS_SAMPLE_MANIFEST="${PHYSICS_SAMPLE_MANIFEST:-$REPO/scripts/eval/physics/physics_thesis_eval_samples.json}"
PHYSICS_COMPLETION_MANIFEST="${PHYSICS_COMPLETION_MANIFEST:-$REPO/scripts/eval/physics/physics_thesis_eval_samples_full.json}"
SKIP_PHYSICS="${SKIP_PHYSICS:-0}"
SKIP_EXTENDED="${SKIP_EXTENDED:-0}"
SKIP_3DFRONT="${SKIP_3DFRONT:-0}"
STAGES="${EVAL_STAGES:-physics,extended,3dfront}"

while (($#)); do
  case "$1" in
    --checkpoint)
      [[ $# -ge 2 && "$2" == *=* ]] || { echo "--checkpoint requires TAG=PATH" >&2; exit 2; }
      MODEL_TAG="${2%%=*}"; CHECKPOINT="${2#*=}"; shift 2 ;;
    --output-root) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; THESIS_EVAL_ROOT=$2; shift 2 ;;
    --3dfront-root) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; THREE_D_FRONT_ROOT=$2; shift 2 ;;
    --3dfront-manifest) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; THREE_D_FRONT_MANIFEST=$2; shift 2 ;;
    --gpus) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; EVAL_GPUS=$2; shift 2 ;;
    --local-gpu-ids) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; EVAL_LOCAL_GPU_IDS=$2; shift 2 ;;
    --physics-manifest) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; PHYSICS_SAMPLE_MANIFEST=$2; shift 2 ;;
    --physics-completion-manifest) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; PHYSICS_COMPLETION_MANIFEST=$2; shift 2 ;;
    --stages) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; STAGES=$2; shift 2 ;;
    --skip-physics) SKIP_PHYSICS=1; shift ;;
    --skip-deforming-behave) SKIP_EXTENDED=1; shift ;;
    --skip-3dfront) SKIP_3DFRONT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

declare -A SELECTED_STAGES=()
IFS=, read -r -a REQUESTED_STAGES <<< "$STAGES"
for stage in "${REQUESTED_STAGES[@]}"; do
  if [[ "$stage" == all ]]; then
    SELECTED_STAGES[physics]=1
    SELECTED_STAGES[extended]=1
    SELECTED_STAGES[3dfront]=1
    SELECTED_STAGES[physics-completion]=1
    SELECTED_STAGES[behave-human-yaw]=1
    SELECTED_STAGES[saved-fit-metrics]=1
    SELECTED_STAGES[explosion-audit]=1
    continue
  fi
  case "$stage" in
    physics|extended|3dfront|physics-completion|behave-human-yaw|saved-fit-metrics|explosion-audit)
      SELECTED_STAGES[$stage]=1 ;;
    *) echo "Unknown evaluation stage: $stage" >&2; usage >&2; exit 2 ;;
  esac
done
[[ "$SKIP_PHYSICS" == 1 ]] && unset 'SELECTED_STAGES[physics]'
[[ "$SKIP_EXTENDED" == 1 ]] && unset 'SELECTED_STAGES[extended]'
[[ "$SKIP_3DFRONT" == 1 ]] && unset 'SELECTED_STAGES[3dfront]'
if ((${#SELECTED_STAGES[@]} == 0)); then
  echo "No evaluation stages selected" >&2
  exit 2
fi

[[ -n "$CHECKPOINT" ]] || CHECKPOINT="$REPO/outputs/ckpts/$MODEL_TAG/checkpoints/010000/transformer_ema"
[[ -n "$MODEL_TAG" ]] || { echo "Checkpoint tag cannot be empty" >&2; exit 2; }
[[ -n "$THREE_D_FRONT_ROOT" ]] || THREE_D_FRONT_ROOT="$THESIS_EVAL_ROOT/3dfront_midi_holdout"
LOG_DIR="${LOG_DIR:-/tmp/${MODEL_TAG}_full_thesis_eval}"
RENDER_ENV="${RENDER_ENV:-com4d}"
INFERENCE_ENV="${INFERENCE_ENV:-com4d}"
IFS=, read -r -a PHYSICAL_GPUS <<< "$EVAL_GPUS"
(( ${#PHYSICAL_GPUS[@]} > 0 )) || { echo "--gpus cannot be empty" >&2; exit 2; }
declare -A SEEN_GPUS=()
for gpu in "${PHYSICAL_GPUS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Invalid physical GPU ID: $gpu" >&2; exit 2; }
  [[ -z "${SEEN_GPUS[$gpu]:-}" ]] || { echo "Duplicate physical GPU ID: $gpu" >&2; exit 2; }
  SEEN_GPUS[$gpu]=1
done
if [[ -z "$EVAL_LOCAL_GPU_IDS" ]]; then
  EVAL_LOCAL_GPU_IDS="$(seq -s, 0 $((${#PHYSICAL_GPUS[@]} - 1)))"
fi
IFS=, read -r -a LOCAL_GPUS <<< "$EVAL_LOCAL_GPU_IDS"
(( ${#LOCAL_GPUS[@]} == ${#PHYSICAL_GPUS[@]} )) || {
  echo "--local-gpu-ids must contain one ID per physical GPU in --gpus" >&2; exit 2;
}
declare -A SEEN_LOCAL_GPUS=()
for gpu in "${LOCAL_GPUS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Invalid process-local GPU ID: $gpu" >&2; exit 2; }
  [[ -z "${SEEN_LOCAL_GPUS[$gpu]:-}" ]] || { echo "Duplicate process-local GPU ID: $gpu" >&2; exit 2; }
  SEEN_LOCAL_GPUS[$gpu]=1
done
PHYSICS_PARALLEL_WORKERS="${PHYSICS_PARALLEL_WORKERS:-${#PHYSICAL_GPUS[@]}}"
export COM4D_REPO_ROOT="$REPO" MODEL_TAG CHECKPOINT THESIS_EVAL_ROOT THREE_D_FRONT_ROOT THREE_D_FRONT_MANIFEST
export PHYSICS_SAMPLE_MANIFEST EVAL_GPUS EVAL_LOCAL_GPU_IDS RENDER_ENV INFERENCE_ENV
export PHYSICS_CUDA_VISIBLE_DEVICES="$EVAL_GPUS" PHYSICS_GPU_IDS="$EVAL_LOCAL_GPU_IDS" PHYSICS_PARALLEL_WORKERS

cd "$REPO"
NEEDS_CHECKPOINT=0
for stage in physics extended 3dfront physics-completion; do
  [[ -n "${SELECTED_STAGES[$stage]:-}" ]] && NEEDS_CHECKPOINT=1
done
if (( NEEDS_CHECKPOINT )) && [[ ! -d "$CHECKPOINT" ]]; then
  echo "Missing checkpoint: $CHECKPOINT" >&2
  exit 1
fi
if [[ -n "${SELECTED_STAGES[physics]:-}" ]] && [[ ! -s "$PHYSICS_SAMPLE_MANIFEST" ]]; then
  echo "Missing physics manifest: $PHYSICS_SAMPLE_MANIFEST" >&2
  exit 1
fi
if [[ -n "${SELECTED_STAGES[physics-completion]:-}" && ! -s "$PHYSICS_COMPLETION_MANIFEST" ]]; then
  echo "Missing full physics manifest: $PHYSICS_COMPLETION_MANIFEST" >&2
  exit 1
fi
if [[ -n "${SELECTED_STAGES[3dfront]:-}" ]] && [[ ! -s "$THREE_D_FRONT_MANIFEST" ]]; then
  echo "Missing MIDI 3D-FRONT holdout manifest" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"
[[ -n "${SELECTED_STAGES[3dfront]:-}" ]] && mkdir -p "$THREE_D_FRONT_ROOT"

echo "=== Physics first-frame, static-context, and yaw evaluations ==="
physics_outputs_complete() {
  python - "$THESIS_EVAL_ROOT" "$MODEL_TAG" "$PHYSICS_SAMPLE_MANIFEST" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

eval_root, model, manifest_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
manifest = json.loads(manifest_path.read_text())

def sample_ids(name):
    samples = manifest.get(name)
    if not isinstance(samples, list) or not samples:
        raise ValueError(f'Missing or empty sample list {name!r} in {manifest_path}')
    return samples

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
    ('physics_eval', 'physics_eval'),
    ('physics_eval_camera_fit_v2', 'physics_eval_camera_fit_v2'),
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

# Evaluation workflow is kept here as a selectable stage.
run_behave_human_yaw_trajectory_eval() (

# Fit one global yaw + translation (scale fixed to one) from the human trajectory only,
# evaluate trajectory metrics under that transform, and render human-only overlays.

COM4D_ROOT="$REPO"
ROOT="${BEHAVE_DOMAIN_GAP_ROOT:-$REPO/outputs/evaluation/behave_domain_gap}"
ENV_NAME="${COM4D_RENDER_ENV:-com4d}"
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
      micromamba run -n "$ENV_NAME" python scripts/eval/human_interaction/fit_behave_human_yaw_transform.py \
        --pred-dir "$pred_dir" \
        --gt-dir "$gt_dir" \
        --output "$metrics" \
        --track object_000 \
        --up-axis y
    else
      echo "[$sample / $model] Reusing human-only alignment $metrics"
    fi

    echo "[$sample / $model] Computing trajectory metrics with that fixed transform"
    micromamba run -n "$ENV_NAME" python scripts/eval/physics/evaluate_physics.py \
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
      micromamba run -n "$ENV_NAME" python scripts/eval/visualization/render_rotating_gt_overlay.py \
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
)

# Evaluation workflow is kept here as a selectable stage.
run_physics_completion() (

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODEL_TAG="${MODEL_TAG:-deform_from_base_lr1e5}"
CHECKPOINT="${CHECKPOINT:-$REPO/outputs/ckpts/$MODEL_TAG/checkpoints/010000/transformer_ema}"
EVAL_ROOT="${THESIS_EVAL_ROOT:-$REPO/outputs/thesis_eval}"
MANIFEST="${PHYSICS_COMPLETION_MANIFEST:-${PHYSICS_SAMPLE_MANIFEST:-$REPO/scripts/eval/physics/physics_thesis_eval_samples_full.json}}"
CUDA_VISIBLE_GPUS="${PHYSICS_CUDA_VISIBLE_DEVICES:-${EVAL_GPUS:-4,5,6,7}}"
GPU_IDS="${PHYSICS_GPU_IDS:-${EVAL_LOCAL_GPU_IDS:-0,1,2,3}}"
PARALLEL_WORKERS="${PHYSICS_PARALLEL_WORKERS:-4}"
LOG="${PHYSICS_COMPLETION_LOG:-/tmp/${MODEL_TAG}_physics_completion.log}"

cd "$REPO"
[[ -d "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 1; }

export PHYSICS_CHECKPOINT="$CHECKPOINT"
export PHYSICS_MODEL_TAG="$MODEL_TAG"
export PHYSICS_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_GPUS"
export PHYSICS_GPU_IDS="$GPU_IDS"
export PHYSICS_PARALLEL_WORKERS="$PARALLEL_WORKERS"
export PHYSICS_SAMPLE_MANIFEST="$MANIFEST"

{
  echo "Physics-only ST1 completion run"
  echo "Checkpoint: $CHECKPOINT"
  echo "Prediction GPUs: $CUDA_VISIBLE_GPUS (local CUDA ids $GPU_IDS; $PARALLEL_WORKERS workers)"
  echo "Manifest: $MANIFEST"
  echo "Existing complete outputs are reused; missing/incomplete predictions, alignments, and metrics are retried."
  run_physics_targeted
  python scripts/eval/physics/report_physics_failure_rates.py \
    "$MANIFEST" "$MODEL_TAG" \
    "$EVAL_ROOT/physics_eval" \
    "$EVAL_ROOT/physics_eval_camera_fit_v2"
} 2>&1 | tee "$LOG"

echo "Report log: $LOG"
)

# Evaluation workflow is kept here as a selectable stage.
run_deformingthings_saved_fit_metrics() (

# Compute per-frame CD/F-score/voxel-IoU and trajectory discrete Frechet
# distance for every prediction sequence/model that has a saved first-frame fit.
# The saved sidecar's prediction and GT transforms are composed into one fixed
# prediction-to-GT transform; no alignment is refit during evaluation.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ENV_NAME="${ENV_NAME:-${RENDER_ENV:-com4d}}"
THESIS_EVAL_ROOT="${THESIS_EVAL_ROOT:-$REPO/outputs/thesis_eval}"
HUMANOID_PREP="${HUMANOID_PREP:-$THESIS_EVAL_ROOT/deformingthings4d_unseen_humanoids/inference_part_motion}"
ANIMAL_PREP="${ANIMAL_PREP:-$THESIS_EVAL_ROOT/deformingthings4d_unseen_animals}"
HUMANOID_GT="${HUMANOID_GT:-$REPO/datasets/processed/deformingthings/humanoids_scaled}"
ANIMAL_GT="${ANIMAL_GT:-$REPO/datasets/processed/deformingthings/animals_scaled}"
IFS=, read -r -a MODEL_TAGS <<< "${SAVED_FIT_MODEL_TAGS:-baseline,deform_base10k_df_refine10k,deform_base10k_df_tripo_refine10k,deform_base10k_matrix_teacher_refine10k}"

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

      micromamba run -n "$ENV_NAME" python "$REPO/scripts/eval/physics/evaluate_physics.py" \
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
  "$HUMANOID_PREP" \
  "$HUMANOID_GT"
run_set \
  "$ANIMAL_PREP" \
  "$ANIMAL_GT"

echo "Evaluation complete. Per-frame reconstruction metrics are under each metrics_first_frame_fit/<sample>/<model>/reconstruction/."
echo "Trajectory discrete Frechet rows are under each metrics_first_frame_fit/<sample>/<model>/trajectory/."
)

# Evaluation workflow is kept here as a selectable stage.
run_dynamic_explosion_audit() (

REPO="$COM4D_REPO_ROOT"
OUT_DIR=${COM4D_EXPLOSION_AUDIT_OUT:-/tmp/com4d_dynamic_explosion_audit}
LOG="$OUT_DIR/audit.log"
mkdir -p "$OUT_DIR"
cd "$REPO"

{
  echo "Read-only dynamic geometry explosion audit"
  echo "Five models; BEHAVE shared 9, Physics shared 60 (13 General + 47 camera-fit), all available DeformingThings4D sequences"
  micromamba run -n "$RENDER_ENV" python scripts/eval/physics/audit_dynamic_explosions.py \
    --output-dir "$OUT_DIR" \
    "$@"
} 2>&1 | tee "$LOG"

echo "Audit log: $LOG"
)

# Evaluation workflow is kept here as a selectable stage.
run_extended_eval() (

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODEL_TAG="${MODEL_TAG:-deform_from_base_lr1e5}"
CHECKPOINT="${CHECKPOINT:-$REPO/outputs/ckpts/$MODEL_TAG/checkpoints/010000/transformer_ema}"
ENV_NAME="${RENDER_ENV:-com4d}"
INFERENCE_ENV="${INFERENCE_ENV:-com4d}"
IFS=, read -r -a GPUS <<< "${EVAL_GPUS:-4,5,6,7}"
CUDA_VISIBLE_GPUS=$(IFS=,; echo "${GPUS[*]}")
LOCAL_GPU_IDS=$(seq -s, 0 $((${#GPUS[@]} - 1)))
LOG_DIR="${EXTENDED_LOG_DIR:-/tmp/${MODEL_TAG}_extended_eval}"

THESIS_EVAL_ROOT="${THESIS_EVAL_ROOT:-$REPO/outputs/thesis_eval}"
HUMANOID_PREP="${HUMANOID_PREP:-$THESIS_EVAL_ROOT/deformingthings4d_unseen_humanoids/inference_part_motion}"
ANIMAL_PREP="${ANIMAL_PREP:-$THESIS_EVAL_ROOT/deformingthings4d_unseen_animals}"
HUMANOID_GT="${HUMANOID_GT:-$REPO/datasets/processed/deformingthings/humanoids_scaled}"
ANIMAL_GT="${ANIMAL_GT:-$REPO/datasets/processed/deformingthings/animals_scaled}"
BEHAVE_ROOT="${BEHAVE_ROOT:-$REPO/outputs/evaluation/behave_domain_gap}"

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
    --object_only_condition --image_size 518 --device cuda --dtype float16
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
    micromamba run -n "$ENV_NAME" python scripts/eval/visualization/render_rotating_gt_overlay.py \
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

    micromamba run -n "$ENV_NAME" python scripts/eval/physics/evaluate_physics.py \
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
  micromamba run -n "$INFERENCE_ENV" python scripts/eval/physics/run_physics_statistical_eval.py \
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
      micromamba run -n "$INFERENCE_ENV" python scripts/eval/physics/run_physics_statistical_eval.py \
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
      micromamba run -n "$ENV_NAME" python scripts/eval/visualization/render_rotating_gt_overlay.py \
        --pred-dir "$pred" --gt-dir "$gt" --pred-track object_000 --gt-track object_000 \
        --no-alignment --gt-yaw-degrees 180 --normalize-from-first-gt-frame \
        --height-axis y --scale-multiplier 1.0 --fit-prediction-component largest \
        --output "$yaw_gif" \
        --view-step-degrees 10 --hold-ms 660 --tick-step-m 0.2 \
        --title-prefix "GT yaw 180; automatic Y-scale; largest human prediction component; first-frame translation ICP"
    fi
    continue
  fi

  micromamba run -n "$ENV_NAME" python scripts/eval/visualization/render_rotating_gt_overlay.py \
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

  micromamba run -n "$ENV_NAME" python scripts/eval/physics/evaluate_physics.py \
    --inference-dir "$pred" --gt-glb-dir "$gt" --output-dir "$traj_out" \
    --trajectory-transform-json "$fit_json" --gt-frame-offset 0 \
    --up-axis y --metadata-up-axis y --alignment-up-axis y \
    --com-method vertex_centroid --trajectory-only

  yaw_dir="$diag/human_first_frame_yaw180_auto_y_scale_translation_icp_largest_component"
  if [[ ! -s "$yaw_dir/human_surface_overlay_rotating.gif" ]]; then
  micromamba run -n "$ENV_NAME" python scripts/eval/visualization/render_rotating_gt_overlay.py \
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
)

# Evaluation workflow is kept here as a selectable stage.
run_physics_targeted() (

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODEL_TAG="${MODEL_TAG:-deform_from_base_lr1e5}"
CHECKPOINT="${CHECKPOINT:-$REPO/outputs/ckpts/$MODEL_TAG/checkpoints/010000/transformer_ema}"
CUDA_VISIBLE_DEVICES=${PHYSICS_CUDA_VISIBLE_DEVICES:-4,5,6,7}
GPU_IDS=${PHYSICS_GPU_IDS:-0,1,2,3}
PARALLEL_WORKERS=${PHYSICS_PARALLEL_WORKERS:-4}

THESIS_EVAL_ROOT="${THESIS_EVAL_ROOT:-$REPO/outputs/thesis_eval}"
PHYSICS_EVAL_ROOT="${PHYSICS_EVAL_ROOT:-$THESIS_EVAL_ROOT/physics_eval}"
CAMERA_FIT_ROOT="${CAMERA_FIT_ROOT:-$THESIS_EVAL_ROOT/physics_eval_camera_fit_v2}"
# Both alignment protocols receive their sample IDs from this one manifest.
SAMPLE_MANIFEST="${PHYSICS_SAMPLE_MANIFEST:-$REPO/scripts/eval/physics/physics_thesis_eval_samples.json}"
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
    run_physics_first_frame \
      "$root" "$CUDA_VISIBLE_DEVICES" "$GPU_IDS" "$PARALLEL_WORKERS" \
      2>&1 | tee "/tmp/${log_prefix}_first_frame.log"

    echo "=== $root: standard-context yaw trajectory evaluation (no static objects) ==="
    PHYSICS_YAW_CONTEXT_MODE=standard run_physics_yaw_trajectory \
      "$root" 2>&1 | tee "/tmp/${log_prefix}_yaw_standard.log"
  else
    echo "No no-static cases for standard-context evaluation in $root"
  fi

  if [[ -n "$static_ids" ]]; then
    export PHYSICS_SAMPLE_IDS="$static_ids"
    echo "=== $root: static-context first-frame evaluation ==="
    run_physics_first_frame_static_context \
      "$root" "$CUDA_VISIBLE_DEVICES" "$GPU_IDS" "$PARALLEL_WORKERS" \
      2>&1 | tee "/tmp/${log_prefix}_static_context.log"

    echo "=== $root: static-context yaw trajectory evaluation ==="
    PHYSICS_YAW_CONTEXT_MODE=static run_physics_yaw_trajectory \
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
)

# Evaluation workflow is kept here as a selectable stage.
run_physics_first_frame() (

if (($# != 4)); then
  echo "Usage: $0 DATASET_ROOT CUDA_VISIBLE_DEVICES GPU_IDS PARALLEL_WORKERS" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
DATASET_ROOT=$1
CUDA_VISIBLE_DEVICES=$2
GPU_IDS=$3
PARALLEL_WORKERS=$4
RUN_ROOT="$DATASET_ROOT/inference_4models"
BLENDER="${BLENDER_BIN:-$REPO/tools/blender-3.6.5-linux-x64/blender}"
BLEND=datasets/synthetic/physics/physics_scene.blend
RENDERER=datasets/synthetic/physics/render_physics_outputs.py
PREPARE_GT=scripts/eval/physics/prepare_physics_dynamic_gt_scenes.py
ENV_NAME="${RENDER_ENV:-com4d}"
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
    baseline) echo "baseline=$REPO/pretrained_weights/COM4D/transformer_ema" ;;
    deform_base10k_df_refine10k) echo "deform_base10k_df_refine10k=$REPO/outputs/ckpts/deform_base10k_df_refine10k/checkpoints/010000/transformer_ema" ;;
    deform_base10k_df_tripo_refine10k) echo "deform_base10k_df_tripo_refine10k=$REPO/outputs/ckpts/deform_base10k_df_tripo_refine10k/checkpoints/010000/transformer_ema" ;;
    deform_base10k_matrix_teacher_refine10k) echo "deform_base10k_matrix_teacher_refine10k=$REPO/outputs/ckpts/deform_base10k_matrix_teacher_refine10k/checkpoints/010000/transformer_ema" ;;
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
micromamba run -n com4d python scripts/eval/physics/run_physics_statistical_eval.py \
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
      micromamba run -n com4d python scripts/eval/physics/run_physics_statistical_eval.py \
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
      overlay_args=()
      [[ "${PHYSICS_TRANSFORMS_ONLY:-0}" == 1 ]] && overlay_args+=(--transforms-only)
      micromamba run -n "$ENV_NAME" python scripts/eval/visualization/render_rotating_gt_overlay.py \
        --pred-dir "$pred" --gt-dir "$GT" --pred-track all --gt-track all \
        --no-alignment --normalize-from-first-gt-frame --height-axis y --scale-multiplier 1.0 \
        --fit-prediction-component largest --output "$fit_gif" \
        --view-step-degrees 360 --hold-ms 660 --tick-step-m 0.2 \
        --title-prefix "First usable prediction frame; automatic Y-scale; per-track largest components; global ICP" \
        "${overlay_args[@]}"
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
      micromamba run -n "$ENV_NAME" python scripts/eval/physics/evaluate_physics.py \
        --inference-dir "$pred" --gt-glb-dir "$raw_gt_scenes" --output-dir "$out/trajectory" \
        --trajectory-transform-json "$fit_json" --gt-frame-offset 0 \
        --up-axis y --metadata-up-axis y --alignment-up-axis y \
        --com-method vertex_centroid --trajectory-only
    fi
  done
done

echo "Pipeline complete for $DATASET_ROOT"
)

# Evaluation workflow is kept here as a selectable stage.
run_physics_first_frame_static_context() (

if (($# != 4)); then
  echo "Usage: $0 DATASET_ROOT CUDA_VISIBLE_DEVICES GPU_IDS PARALLEL_WORKERS" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
DATASET_ROOT=$1
CUDA_VISIBLE_DEVICES=$2
GPU_IDS=$3
PARALLEL_WORKERS=$4
# Separate tree: never reuses or overwrites inference_4models or its metrics.
RUN_ROOT="$DATASET_ROOT/inference_4models_static_context"
BLENDER="${BLENDER_BIN:-$REPO/tools/blender-3.6.5-linux-x64/blender}"
BLEND=datasets/synthetic/physics/physics_scene.blend
RENDERER=datasets/synthetic/physics/render_physics_outputs.py
PREPARE_GT=scripts/eval/physics/prepare_physics_dynamic_gt_scenes.py
ENV_NAME="${RENDER_ENV:-com4d}"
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
    baseline) echo "baseline=$REPO/pretrained_weights/COM4D/transformer_ema" ;;
    deform_base10k_df_refine10k) echo "deform_base10k_df_refine10k=$REPO/outputs/ckpts/deform_base10k_df_refine10k/checkpoints/010000/transformer_ema" ;;
    deform_base10k_df_tripo_refine10k) echo "deform_base10k_df_tripo_refine10k=$REPO/outputs/ckpts/deform_base10k_df_tripo_refine10k/checkpoints/010000/transformer_ema" ;;
    deform_base10k_matrix_teacher_refine10k) echo "deform_base10k_matrix_teacher_refine10k=$REPO/outputs/ckpts/deform_base10k_matrix_teacher_refine10k/checkpoints/010000/transformer_ema" ;;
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
micromamba run -n com4d python scripts/eval/physics/run_physics_statistical_eval.py \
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
      if ! micromamba run -n com4d python scripts/eval/physics/run_physics_statistical_eval.py \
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
  micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_static_metric_inputs.py \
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
      overlay_args=()
      [[ "${PHYSICS_TRANSFORMS_ONLY:-0}" == 1 ]] && overlay_args+=(--transforms-only)
      if ! micromamba run -n "$ENV_NAME" python scripts/eval/visualization/render_rotating_gt_overlay.py \
        --pred-dir "$pred" --gt-dir "$GT" --pred-track all --gt-track all \
        --no-alignment --normalize-from-first-gt-frame --height-axis y --scale-multiplier 1.0 \
        --fit-prediction-component largest --output "$fit_gif" \
        --view-step-degrees 360 --hold-ms 660 --tick-step-m 0.2 \
        --title-prefix "First usable prediction frame; automatic Y-scale; per-track largest components; global ICP" \
        "${overlay_args[@]}"; then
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
      if ! micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_dynamic_prediction_scenes.py \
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
      if ! micromamba run -n "$ENV_NAME" python scripts/eval/physics/evaluate_physics.py \
        --inference-dir "$pred" --gt-glb-dir "$raw_gt_scenes" --output-dir "$out/trajectory" \
        --trajectory-transform-json "$fit_json" --gt-frame-offset 0 \
        --up-axis y --metadata-up-axis y --alignment-up-axis y \
        --com-method vertex_centroid --trajectory-only; then
        echo "Warning: Fréchet metric failed for $sample/$model; continuing"
      fi
    fi

    static_pred="$RUN_ROOT/metrics_static_prediction_views/$sample/$model"
    if ! micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_static_metric_inputs.py \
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
)

# Evaluation workflow is kept here as a selectable stage.
run_physics_yaw_trajectory() (
shopt -s nullglob

if (($# < 1)); then
  echo "Usage: $0 DATASET_ROOT [DATASET_ROOT ...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ENV_NAME="${RENDER_ENV:-com4d}"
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
    if ! micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_dynamic_gt_scenes.py \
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
      micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_dynamic_gt_scenes.py \
        --metadata "$metadata" --gt-tracks "$gt_tracks" --output-dir "$gt_scenes" --frames "$NFRAMES"
    fi

    static_gt="$EVAL/ground_truth_static_objects/$sample"
    if (( static_count )) && [[ ! -s "$static_gt/objects.json" ]]; then
      micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_static_metric_inputs.py \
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
        if ! micromamba run -n "$ENV_NAME" python scripts/eval/physics/evaluate_physics.py \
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
        if ! micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_dynamic_prediction_scenes.py \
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
          if ! micromamba run -n "$ENV_NAME" python scripts/eval/physics/prepare_physics_static_metric_inputs.py \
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
)

if [[ -n "${SELECTED_STAGES[physics]:-}" ]]; then
if [[ "${FORCE_PHYSICS:-0}" == "1" ]]; then
  echo "FORCE_PHYSICS=1; rerunning Physics checks and retrying incomplete metrics"
  run_physics_targeted \
    2>&1 | tee "$LOG_DIR/physics.log"
elif physics_outputs_complete; then
  echo "Physics outputs already exist for all 63 samples; skipping the Physics stage. Set FORCE_PHYSICS=1 to rerun its checks."
else
  echo "Physics outputs are incomplete; running the targeted Physics evaluation"
  run_physics_targeted \
    2>&1 | tee "$LOG_DIR/physics.log"
fi
else
  echo "Skipping physics (not selected)"
fi

echo "=== DeformingThings4D and BEHAVE evaluations ==="
if [[ -n "${SELECTED_STAGES[extended]:-}" ]]; then
  EXTENDED_LOG_DIR="$LOG_DIR/extended" run_extended_eval \
    2>&1 | tee "$LOG_DIR/deformingthings_behave.log"
else
  echo "Skipping DeformingThings4D and BEHAVE (not selected)"
fi

if [[ -n "${SELECTED_STAGES[3dfront]:-}" ]]; then
  echo "=== 3D-FRONT MIDI holdout prediction stage on physical GPUs $EVAL_GPUS ==="
  CUDA_VISIBLE_DEVICES="$EVAL_GPUS" python scripts/eval/evaluate_3dfront_checkpoints.py \
    --manifest "$THREE_D_FRONT_MANIFEST" \
    --output-dir "$THREE_D_FRONT_ROOT" \
    --stage predict \
    --device cuda \
    --checkpoint "$MODEL_TAG=$CHECKPOINT" \
    --gpu-ids "$EVAL_LOCAL_GPU_IDS" \
    --workers-per-gpu "${EVAL_WORKERS_PER_GPU:-1}" \
    --metric-protocol midi \
    --resume \
    2>&1 | tee "$LOG_DIR/3dfront_predict.log"

  echo "=== 3D-FRONT MIDI holdout metrics stage on CPU ==="
  python scripts/eval/evaluate_3dfront_checkpoints.py \
    --manifest "$THREE_D_FRONT_MANIFEST" \
    --output-dir "$THREE_D_FRONT_ROOT" \
    --stage metrics \
    --device cpu \
    --checkpoint "$MODEL_TAG=$CHECKPOINT" \
    --metric-protocol midi \
    --metrics-suffix midi \
    --resume-metrics \
    2>&1 | tee "$LOG_DIR/3dfront_metrics.log"
fi

if [[ -n "${SELECTED_STAGES[physics-completion]:-}" ]]; then
  PHYSICS_SAMPLE_MANIFEST="$PHYSICS_COMPLETION_MANIFEST" \
    run_physics_completion \
    2>&1 | tee "$LOG_DIR/physics_completion.log"
fi

if [[ -n "${SELECTED_STAGES[behave-human-yaw]:-}" ]]; then
  run_behave_human_yaw_trajectory_eval \
    2>&1 | tee "$LOG_DIR/behave_human_yaw.log"
fi

if [[ -n "${SELECTED_STAGES[saved-fit-metrics]:-}" ]]; then
  run_deformingthings_saved_fit_metrics \
    2>&1 | tee "$LOG_DIR/deformingthings_saved_fit_metrics.log"
fi

if [[ -n "${SELECTED_STAGES[explosion-audit]:-}" ]]; then
  COM4D_EXPLOSION_AUDIT_OUT="${COM4D_EXPLOSION_AUDIT_OUT:-$LOG_DIR/explosion_audit}" \
    run_dynamic_explosion_audit \
    2>&1 | tee "$LOG_DIR/explosion_audit.log"
fi

echo "Evaluation complete for $MODEL_TAG (stages: $STAGES). Logs are under $LOG_DIR."
