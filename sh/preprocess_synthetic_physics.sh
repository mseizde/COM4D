#!/usr/bin/env bash
set -euo pipefail

# Build the five synthetic interaction collections used by thesis training:
# four procedural collections plus the Kubric/GSO asset collection.
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

ENV_NAME="${ENV_NAME:-com4d}"
DATA_ROOT="${PHYSICS_DATA_ROOT:-$REPO/../datasets/processed/physics}"
JSON_ROOT="${PHYSICS_JSON_ROOT:-$REPO/dataset_json}"
BLENDER_BIN="${BLENDER_BIN:-blender}"
KUBRIC_ROOT="${KUBRIC_ROOT:-$REPO/../kubric}"
PROCEDURAL_WORKERS="${PROCEDURAL_WORKERS:-4}"
PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
RESOLUTION="${RESOLUTION:-512}"
BLENDER_SAMPLES="${BLENDER_SAMPLES:-32}"
NUM_FRAMES="${NUM_FRAMES:-48}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
RUN_PROCEDURAL="${RUN_PROCEDURAL:-1}"
RUN_GSO="${RUN_GSO:-1}"
GSO_MANIFEST="${GSO_MANIFEST:-gs://kubric-public/assets/GSO/GSO.json}"
GSO_ASSET_CACHE="${GSO_ASSET_CACHE:-$DATA_ROOT/raw_kubric_gso_300/_kubric_asset_cache}"

mkdir -p "$DATA_ROOT" "$JSON_ROOT"
export PYTHONPATH="$KUBRIC_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_com4d() {
  micromamba run -n "$ENV_NAME" python "$@"
}

run_procedural_collection() {
  local name="$1" count="$2" scenarios="$3" points="$4"
  local raw="$DATA_ROOT/raw_$name"
  local processed="$DATA_ROOT/processed_$name"
  local manifest="$JSON_ROOT/${name}.json"
  local resume_args=()
  if [[ "$SKIP_EXISTING" == "1" ]]; then
    resume_args+=(--skip-existing)
  fi
  echo "=== Synthetic physics collection: $name ($count sequences) ==="
  run_com4d datasets/synthetic/physics/generate_physics_dataset.py \
    --num-samples "$count" \
    --num-frames "$NUM_FRAMES" \
    --scenarios "$scenarios" \
    --workers "$PROCEDURAL_WORKERS" \
    --preprocess-workers "$PREPROCESS_WORKERS" \
    --raw-root "$raw" \
    --processed-root "$processed" \
    --json-output "$manifest" \
    --blender-bin "$BLENDER_BIN" \
    --device CPU \
    --resolution "$RESOLUTION" \
    --samples "$BLENDER_SAMPLES" \
    --num-points "$points" \
    --include-static-parts \
    --write-masks \
    --keep-raw \
    "${resume_args[@]}"
}

if [[ "$RUN_PROCEDURAL" == "1" ]]; then
  run_procedural_collection \
    physics_train_100_static_seqnorm_32768_clean \
    "${BALL_SAMPLES:-100}" \
    "${BALL_SCENARIOS:-two_ball_collision,ball_drop,wall_impact,rolling_occluder}" \
    "${BALL_POINTS:-32768}"
  run_procedural_collection \
    physics_cuboids_75_seqnorm_static_masks_clean \
    "${CUBOID_SAMPLES:-75}" \
    "${CUBOID_SCENARIOS:-cuboid_drop,cuboid_tip,cube_slide}" \
    "${CUBOID_POINTS:-32768}"
  run_procedural_collection \
    physics_interaction_support_100_seqnorm_static_clean \
    "${SUPPORT_SAMPLES:-100}" \
    "${SUPPORT_SCENARIOS:-cylinder_ramp,stacked_cuboids,table_edge_fall,rigid_push}" \
    "${SUPPORT_POINTS:-32768}"
  run_procedural_collection \
    physics_partial_visibility_100_seqnorm_static_clean \
    "${OCCLUDED_SAMPLES:-100}" \
    "${OCCLUDED_SCENARIOS:-rolling_occluder,ball_bounce_static_cube,sphere_hits_cuboid_occluded,cuboid_tip_occluded,cuboid_fall_occluded}" \
    "${OCCLUDED_POINTS:-32768}"
fi

if [[ "$RUN_GSO" == "1" ]]; then
  raw="$DATA_ROOT/raw_kubric_gso_300"
  processed="$DATA_ROOT/processed_kubric_gso_300"
  manifest="$JSON_ROOT/physics_kubric_gso_300_masks_clean.json"
  report="$JSON_ROOT/physics_kubric_gso_300_masks_clean_report.json"
  resume_args=()
  if [[ "$SKIP_EXISTING" == "1" ]]; then
    resume_args+=(--skip-existing)
  fi
  echo "=== Kubric/GSO physics collection (300 sequences) ==="
  run_com4d datasets/synthetic/physics/generate_kubric_gso_physics_dataset.py \
    --output-root "$raw" \
    --gso-manifest "$GSO_MANIFEST" \
    --asset-cache-dir "$GSO_ASSET_CACHE" \
    --num-frames "$NUM_FRAMES" \
    --resolution "$RESOLUTION" \
    --samples "$BLENDER_SAMPLES" \
    --engine BLENDER_EEVEE \
    --blender-bin "$BLENDER_BIN" \
    --focused-v2 \
    "${resume_args[@]}"
  run_com4d datasets/synthetic/physics/preprocess_physics_outputs.py \
    --input-root "$raw" \
    --output-root "$processed" \
    --json-output "$manifest" \
    --num-points 65536 \
    --sphere-subdivisions 4 \
    --workers "$PREPROCESS_WORKERS" \
    --include-parts \
    --include-static-parts \
    --sequence-normalize-surfaces \
    --copy-masks \
    --require-masks \
    --no-write-glb
  run_com4d datasets/synthetic/physics/clean_border_frames.py \
    --manifest "$manifest" \
    --object-prefix asset_ \
    --workers "$PREPROCESS_WORKERS" \
    --apply \
    --report "$report" \
    --backup-dir "${PHYSICS_BACKUP_DIR:-$REPO/outputs/data_cleanup}"
fi

echo "Synthetic physics preprocessing finished. Raw, processed, and manifest files are under $DATA_ROOT and $JSON_ROOT."
echo "The simulator stores physics coordinates as +Z-up; use the repository's documented conversion step before training if required."
