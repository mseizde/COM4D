#!/usr/bin/env bash
# End-to-end first-frame SAM3D scene conditioning followed by COM4D inference.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  run_sam3d_first_frame_com4d.sh SAMPLE [options]

Options:
  --input-root DIR    Prepared HUMOTO root (contains humoto_input/); defaults to
                      /mnt/mocap_b/work/com4d/outputs/thesis_eval/humoto_late_sequences/inference_part_motion
  --output-root DIR   Fresh directory for COM4D predictions (required to be unused
                      for this sample); defaults to <input-root>/predictions_sam3d_first_frame_auto
  --sam3d-root DIR    SAM3D prediction/artifact root; defaults to
                      <input-root>/sam3d_objects_first_frame
  --gpu ID            Physical GPU; default 2
  --help              Show this help

Runs SAM3D internal_raw/seed 42 on the first-frame masks, assembles a placed
scene, prepares TripoSG latents, then runs all four COM4D checkpoints.
EOF
}

if [[ $# -lt 1 ]]; then usage >&2; exit 2; fi
SAMPLE=$1; shift
INPUT_ROOT=/mnt/mocap_b/work/com4d/outputs/thesis_eval/humoto_late_sequences/inference_part_motion
OUTPUT_ROOT=
SAM3D_ROOT=
GPU=2
while [[ $# -gt 0 ]]; do
  case "$1" in
    --input-root) INPUT_ROOT=$2; shift 2 ;;
    --output-root) OUTPUT_ROOT=$2; shift 2 ;;
    --sam3d-root) SAM3D_ROOT=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

REPO=/data/mseizde/com4d/COM4D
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

mkdir -p "$SAM_SAMPLE" "$OUTPUT_ROOT"
cd "$REPO"

BASE=pretrained_weights/TripoSG
declare -a MODELS=(
  baseline=/data/mseizde/com4d/COM4D/pretrained_weights/COM4D/transformer_ema
  deform_base10k_df_refine10k=/mnt/mocap_b/work/com4d/outputs/ckpts/deform_base10k_df_refine10k/checkpoints/010000/transformer_ema
  deform_base10k_df_tripo_refine10k=/mnt/mocap_b/work/com4d/outputs/ckpts/deform_base10k_df_tripo_refine10k/checkpoints/010000/transformer_ema
  deform_base10k_matrix_teacher_refine8k=/mnt/mocap_b/work/com4d/outputs/ckpts/deform_base10k_matrix_teacher_refine10k/checkpoints/008000/transformer_ema
)
for entry in "${MODELS[@]}"; do
  transformer=${entry#*=}
  [[ -s "$transformer/config.json" ]] || { echo "Missing transformer config: $transformer/config.json" >&2; exit 1; }
done

micromamba run -n com4d python scripts/inference/build_humoto_sam3d_manifest.py \
  --input-root "$INPUT_ROOT" --sample "$SAMPLE" --output "$MANIFEST"

CUDA_VISIBLE_DEVICES="$GPU" micromamba run -n sam3d-objects python \
  scripts/inference/run_sam3d_teacher_audit.py \
  --manifest "$MANIFEST" --output-dir "$SAM_SAMPLE/predictions" \
  --variant internal_raw --seeds 42 --no-render-previews --no-render-alignment

micromamba run -n com4d python scripts/inference/assemble_sam3d_first_frame_scene.py \
  --manifest "$MANIFEST" --predictions "$SAM_SAMPLE/predictions" \
  --output-dir "$SAM_SAMPLE/placed_scene" --sample "$SAMPLE" --seed 42

readarray -t ORDER_DATA < <(micromamba run -n com4d python - "$SAMPLE_ROOT/humoto_metadata.json" <<'PY'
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

CUDA_VISIBLE_DEVICES="$GPU" micromamba run -n com4d python \
  scripts/inference/prepare_sam3d_triposg_conditioning.py \
  --scene-glb "$SAM_SAMPLE/placed_scene/sam3d_first_frame_camera_space.glb" \
  --output-dir "$COND" \
  --base-weights-dir pretrained_weights/TripoSG \
  --object-order "$OBJECT_ORDER" --dynamic-count "$DYNAMIC_COUNT" \
  --device cuda:0 --num-tokens 1024 --num-points 204800 --seed 0

FRAME_COUNT=$(find "$SAMPLE_ROOT/frames" -maxdepth 1 -type f -name 'frame_*.png' | wc -l)
[[ "$FRAME_COUNT" -gt 0 ]] || { echo "No input frames in $SAMPLE_ROOT/frames" >&2; exit 1; }
END_IDX=$FRAME_COUNT

for entry in "${MODELS[@]}"; do
  tag=${entry%%=*}; transformer=${entry#*=}
  CUDA_VISIBLE_DEVICES="$GPU" micromamba run -n com4d python src/inference_com4d.py \
    --frames_dir "$SAMPLE_ROOT/frames" --masks_dir "$SAMPLE_ROOT/masks" \
    --masks_static_dir "$SAMPLE_ROOT/masks_static" \
    --frames_start_idx 0 --frames_end_idx "$END_IDX" --first_frame_index 0 \
    --scene_num_parts "$SCENE_PARTS" --dynamic_num_parts "$DYNAMIC_COUNT" \
    --num_tokens 1024 --scene_steps 50 --dynamic_steps 50 \
    --scene_guidance 7 --dynamic_guidance 7 --dynamic_ar_block_size 4 \
    --dynamic_max_memory_frames 8 --image_size 518 --object_only_condition \
    --device cuda --dtype float16 --seed 0 \
    --no-render_predicted_room --no-room_augment_animations \
    --base_weights_dir "$BASE" --transformer_dir "$transformer" \
    --output_dir "$OUT_SAMPLE" --tag "$tag" --no-timestamp-output \
    --initial-dynamic-latents "$COND/sam3d_initial_dynamic_latents.npy" \
    --gt-initial-dynamic-mesh "$SAM_SAMPLE/placed_scene/sam3d_first_frame_camera_space.glb" \
    --gt-initial-dynamic-mesh-node-groups "$DYNAMIC_GROUPS" \
    --static-context-latents "$COND/sam3d_static_context_latents.npy" \
    --gt-static-context-mesh "$SAM_SAMPLE/placed_scene/sam3d_first_frame_camera_space.glb" \
    --gt-static-context-mesh-node-groups "$STATIC_GROUPS" \
    2>&1 | tee -a "$OUTPUT_ROOT/inference.log"
done

echo "Rendering no-room prediction GIFs with the dedicated com4d-render environment"
PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless micromamba run -n com4d-render python \
  scripts/inference/render_sam3d_first_frame_prediction_gifs.py \
  --prediction-root "$OUT_SAMPLE" \
  --frames-dir "$SAMPLE_ROOT/frames"

echo "Completed SAM3D-conditioned COM4D inference: $OUT_SAMPLE"
