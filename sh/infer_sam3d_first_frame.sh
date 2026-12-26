#!/usr/bin/env bash
# End-to-end first-frame SAM3D scene conditioning followed by COM4D inference.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash sh/infer_sam3d_first_frame.sh SAMPLE [options]

Options:
  --input-root DIR       Prepared HUMOTO root (contains humoto_input/)
  --output-root DIR      Fresh COM4D prediction root
  --sam3d-root DIR       Fresh SAM3D prediction/artifact root
  --checkpoint TAG=PATH  COM4D transformer checkpoint; repeat to select models
  --gpus IDS             Physical GPUs for parallel COM4D checkpoints (default: 0)
  --sam3d-gpu ID         Physical GPU for SAM3D and latent preparation (default: first --gpus ID)
  --tripo-weights-dir D  TripoSG base weights directory
  --sam3d-repo DIR       SAM 3D Objects repository
  --sam3d-env NAME       Micromamba env (default: sam3d-objects)
  --com4d-env NAME       Micromamba env (default: com4d)
  --render-env NAME      Micromamba env for GIF rendering (default: com4d)
  --help                 Show this help

Runs SAM3D internal_raw/seed 42 on first-frame masks, assembles a placed scene,
prepares TripoSG latents, then runs the selected COM4D checkpoints. Each selected
checkpoint runs on one GPU; up to one checkpoint per listed GPU runs concurrently.
EOF
}

if [[ $# -lt 1 || "$1" == --help ]]; then usage; exit 0; fi
SAMPLE=$1; shift
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
INPUT_ROOT="${HUMOTO_INPUT_ROOT:-$REPO/outputs/thesis_eval/humoto_late_sequences/inference_part_motion}"
OUTPUT_ROOT=
SAM3D_ROOT=
GPU_LIST="${SAM3D_COM4D_GPUS:-0}"
SAM3D_GPU=
BASE="${TRIPOSG_WEIGHTS_DIR:-$REPO/pretrained_weights/TripoSG}"
SAM3D_REPO="${SAM3D_REPO:-$REPO/../sam-3d-objects}"
SAM3D_ENV="${SAM3D_ENV:-sam3d-objects}"
COM4D_ENV="${COM4D_ENV:-com4d}"
RENDER_ENV="${RENDER_ENV:-com4d}"
declare -a MODELS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --input-root) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; INPUT_ROOT=$2; shift 2 ;;
    --output-root) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; OUTPUT_ROOT=$2; shift 2 ;;
    --sam3d-root) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; SAM3D_ROOT=$2; shift 2 ;;
    --checkpoint) [[ $# -ge 2 && "$2" == *=* ]] || { echo "--checkpoint requires TAG=PATH" >&2; exit 2; }; MODELS+=("$2"); shift 2 ;;
    --gpus) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; GPU_LIST=$2; shift 2 ;;
    --sam3d-gpu) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; SAM3D_GPU=$2; shift 2 ;;
    --tripo-weights-dir) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; BASE=$2; shift 2 ;;
    --sam3d-repo) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; SAM3D_REPO=$2; shift 2 ;;
    --sam3d-env) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; SAM3D_ENV=$2; shift 2 ;;
    --com4d-env) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; COM4D_ENV=$2; shift 2 ;;
    --render-env) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; RENDER_ENV=$2; shift 2 ;;
    --help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ((${#MODELS[@]} == 0)); then
  MODELS=(
    "baseline=$REPO/pretrained_weights/COM4D/transformer_ema"
    "deform_base10k_df_refine10k=$REPO/outputs/ckpts/deform_base10k_df_refine10k/checkpoints/010000/transformer_ema"
    "deform_base10k_df_tripo_refine10k=$REPO/outputs/ckpts/deform_base10k_df_tripo_refine10k/checkpoints/010000/transformer_ema"
    "deform_base10k_matrix_teacher_refine10k=$REPO/outputs/ckpts/deform_base10k_matrix_teacher_refine10k/checkpoints/010000/transformer_ema"
  )
fi
IFS=, read -r -a GPUS <<< "$GPU_LIST"
(( ${#GPUS[@]} > 0 )) || { echo "--gpus cannot be empty" >&2; exit 2; }
declare -A SEEN_GPUS=()
for gpu in "${GPUS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Invalid GPU ID: $gpu" >&2; exit 2; }
  [[ -z "${SEEN_GPUS[$gpu]:-}" ]] || { echo "Duplicate GPU ID: $gpu" >&2; exit 2; }
  SEEN_GPUS[$gpu]=1
done
[[ -n "$SAM3D_GPU" ]] || SAM3D_GPU="${GPUS[0]}"
[[ "$SAM3D_GPU" =~ ^[0-9]+$ ]] || { echo "Invalid SAM3D GPU ID: $SAM3D_GPU" >&2; exit 2; }
INPUT_ROOT=$(realpath -e "$INPUT_ROOT")
SAMPLE_ROOT="$INPUT_ROOT/humoto_input/$SAMPLE"
[[ -d "$SAMPLE_ROOT" ]] || { echo "Missing prepared sample: $SAMPLE_ROOT" >&2; exit 1; }
[[ -f "$SAMPLE_ROOT/humoto_metadata.json" ]] || { echo "Missing humoto_metadata.json in $SAMPLE_ROOT" >&2; exit 1; }
[[ -n "$OUTPUT_ROOT" ]] || OUTPUT_ROOT="$INPUT_ROOT/predictions_sam3d_first_frame_auto"
[[ -n "$SAM3D_ROOT" ]] || SAM3D_ROOT="$INPUT_ROOT/sam3d_objects_first_frame"
OUTPUT_ROOT=$(realpath -m "$OUTPUT_ROOT")
SAM3D_ROOT=$(realpath -m "$SAM3D_ROOT")
SAM_SAMPLE="$SAM3D_ROOT/$SAMPLE"
OUT_SAMPLE="$OUTPUT_ROOT/$SAMPLE"
COND="$SAM_SAMPLE/triposg_conditioning"
MANIFEST="$SAM_SAMPLE/manifest.json"
[[ ! -e "$OUT_SAMPLE" ]] || { echo "Refusing to overwrite inference output: $OUT_SAMPLE" >&2; exit 1; }
[[ ! -e "$SAM_SAMPLE" ]] || { echo "SAM3D output already exists: $SAM_SAMPLE (choose a fresh --sam3d-root)" >&2; exit 1; }

cd "$REPO"
[[ -d "$SAM3D_REPO" ]] || { echo "Missing SAM 3D Objects repository: $SAM3D_REPO" >&2; exit 1; }

for entry in "${MODELS[@]}"; do
  [[ "$entry" == *=* ]] || { echo "Invalid checkpoint entry: $entry" >&2; exit 2; }
  tag=${entry%%=*}
  transformer=${entry#*=}
  [[ "$tag" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "Invalid checkpoint tag: $tag" >&2; exit 2; }
  [[ -s "$transformer/config.json" ]] || { echo "Missing transformer config: $transformer/config.json" >&2; exit 1; }
done
[[ -s "$BASE/vae/config.json" || -s "$BASE/config.json" ]] || { echo "Missing TripoSG weights under $BASE" >&2; exit 1; }
mkdir -p "$SAM_SAMPLE" "$OUTPUT_ROOT"

micromamba run -n "$COM4D_ENV" python scripts/inference/sam3d_init/build_humoto_sam3d_manifest.py \
  --input-root "$INPUT_ROOT" --sample "$SAMPLE" --output "$MANIFEST"

CUDA_VISIBLE_DEVICES="$SAM3D_GPU" micromamba run -n "$SAM3D_ENV" python \
  scripts/inference/sam3d_init/run_sam3d_inference.py \
  --manifest "$MANIFEST" --output-dir "$SAM_SAMPLE/predictions" \
  --sam3d-repo "$SAM3D_REPO" --variant internal_raw --seeds 42

micromamba run -n "$COM4D_ENV" python scripts/inference/sam3d_init/assemble_sam3d_first_frame_scene.py \
  --manifest "$MANIFEST" --predictions "$SAM_SAMPLE/predictions" \
  --output-dir "$SAM_SAMPLE/placed_scene" --sample "$SAMPLE" --seed 42

readarray -t ORDER_DATA < <(micromamba run -n "$COM4D_ENV" python - "$SAMPLE_ROOT/humoto_metadata.json" <<'PY'
import json, sys
m=json.load(open(sys.argv[1]))
d=sorted(m['dynamic_parts'], key=lambda x:int(x['index']))
s=sorted(m['static_parts'], key=lambda x:int(x['index']))
print(','.join(str(x['name']) for x in d+s))
print(len(d))
print(','.join(str(x['name']) for x in d))
print(','.join(str(x['name']) for x in s))
print(len(s))
PY
)
OBJECT_ORDER=${ORDER_DATA[0]}
DYNAMIC_COUNT=${ORDER_DATA[1]}
DYNAMIC_GROUPS=${ORDER_DATA[2]}
STATIC_GROUPS=${ORDER_DATA[3]}
SCENE_PARTS=${ORDER_DATA[4]}

CUDA_VISIBLE_DEVICES="$SAM3D_GPU" micromamba run -n "$COM4D_ENV" python \
  scripts/inference/sam3d_init/prepare_sam3d_triposg_conditioning.py \
  --scene-glb "$SAM_SAMPLE/placed_scene/sam3d_first_frame_camera_space.glb" \
  --output-dir "$COND" \
  --base-weights-dir "$BASE" \
  --object-order "$OBJECT_ORDER" --dynamic-count "$DYNAMIC_COUNT" \
  --device cuda:0 --num-tokens 1024 --num-points 204800 --seed 0

FRAME_COUNT=$(find "$SAMPLE_ROOT/frames" -maxdepth 1 -type f -name 'frame_*.png' | wc -l)
[[ "$FRAME_COUNT" -gt 0 ]] || { echo "No input frames in $SAMPLE_ROOT/frames" >&2; exit 1; }
END_IDX=$FRAME_COUNT

run_checkpoint() {
  local tag="$1" transformer="$2" gpu="$3"
  CUDA_VISIBLE_DEVICES="$gpu" micromamba run -n "$COM4D_ENV" python src/inference_com4d.py \
    --frames_dir "$SAMPLE_ROOT/frames" --masks_dir "$SAMPLE_ROOT/masks" \
    --masks_static_dir "$SAMPLE_ROOT/masks_static" \
    --frames_start_idx 0 --frames_end_idx "$END_IDX" --first_frame_index 0 \
    --scene_num_parts "$SCENE_PARTS" --dynamic_num_parts "$DYNAMIC_COUNT" \
    --num_tokens 1024 --scene_steps 50 --dynamic_steps 50 \
    --scene_guidance 7 --dynamic_guidance 7 --dynamic_ar_block_size 4 \
    --dynamic_max_memory_frames 8 --image_size 518 --object_only_condition \
    --device cuda --dtype float16 --seed 0 \
    --base_weights_dir "$BASE" --transformer_dir "$transformer" \
    --output_dir "$OUT_SAMPLE" --tag "$tag" --no-timestamp-output \
    --initial-dynamic-latents "$COND/sam3d_initial_dynamic_latents.npy" \
    --gt-initial-dynamic-mesh "$SAM_SAMPLE/placed_scene/sam3d_first_frame_camera_space.glb" \
    --gt-initial-dynamic-mesh-node-groups "$DYNAMIC_GROUPS" \
    --static-context-latents "$COND/sam3d_static_context_latents.npy" \
    --gt-static-context-mesh "$SAM_SAMPLE/placed_scene/sam3d_first_frame_camera_space.glb" \
    --gt-static-context-mesh-node-groups "$STATIC_GROUPS" \
    2>&1 | tee "$OUTPUT_ROOT/${SAMPLE}_${tag}.log"
}

run_pending() {
  local status=0 pid
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then status=1; fi
  done
  PIDS=()
  return "$status"
}

declare -a PIDS=()
declare -a MODEL_TAGS=()
model_index=0
for entry in "${MODELS[@]}"; do
  tag=${entry%%=*}; transformer=${entry#*=}
  MODEL_TAGS+=("$tag")
  gpu_index=$((model_index % ${#GPUS[@]}))
  run_checkpoint "$tag" "$transformer" "${GPUS[$gpu_index]}" &
  PIDS+=("$!")
  ((model_index += 1))
  if ((${#PIDS[@]} == ${#GPUS[@]})); then run_pending || exit 1; fi
done
if ((${#PIDS[@]})); then run_pending || exit 1; fi

echo "Rendering no-room prediction GIFs in the $RENDER_ENV environment"
MODEL_LIST=$(IFS=,; echo "${MODEL_TAGS[*]}")
if ! PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless micromamba run -n "$RENDER_ENV" python \
  scripts/inference/sam3d_init/render_sam3d_first_frame_prediction_gifs.py \
  --prediction-root "$OUT_SAMPLE" \
  --frames-dir "$SAMPLE_ROOT/frames" \
  --models "$MODEL_LIST"; then
  echo "[warn] Prediction GIF rendering failed; COM4D inference outputs remain available under $OUT_SAMPLE" >&2
fi

echo "Completed SAM3D-conditioned COM4D inference: $OUT_SAMPLE"
