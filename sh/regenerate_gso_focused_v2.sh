#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COM4D_REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$REPO"
KUBRIC_ROOT="${KUBRIC_ROOT:-$REPO/../kubric}"
BLENDER_BIN="${BLENDER_BIN:-blender}"
DATA_ROOT="${PHYSICS_DATA_ROOT:-$REPO/../datasets/processed/physics}"
OUTPUT_ROOT="${DATA_ROOT}/raw_kubric_gso_300_v2_focused"
PROCESSED_ROOT="${DATA_ROOT}/processed_kubric_gso_300_v2_focused"
ASSET_CACHE_DIR="${ASSET_CACHE_DIR:-${DATA_ROOT}/raw_kubric_gso_300_v1/_kubric_asset_cache}"
MANIFEST="${PHYSICS_MANIFEST:-$REPO/dataset_json/physics_kubric_gso_300_v2_focused_masks_clean.json}"
REPORT="${PHYSICS_CLEAN_REPORT:-$REPO/dataset_json/physics_kubric_gso_300_v2_focused_masks_clean_report.json}"
BACKUP_DIR="${PHYSICS_BACKUP_DIR:-$REPO/outputs/data_cleanup}"
export PYTHONPATH="$KUBRIC_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
micromamba run -n com4d python datasets/synthetic/physics/generate_kubric_gso_physics_dataset.py \
  --focused-v2 --skip-existing --output-root "$OUTPUT_ROOT" \
  --asset-cache-dir "$ASSET_CACHE_DIR" \
  --num-frames 48 --resolution 1024 --samples 32 --engine BLENDER_EEVEE \
  --blender-bin "$BLENDER_BIN"
micromamba run -n com4d python datasets/synthetic/physics/preprocess_physics_outputs.py \
  --input-root "$OUTPUT_ROOT" --output-root "$PROCESSED_ROOT" --json-output "$MANIFEST" \
  --num-points 65536 --sphere-subdivisions 4 --workers 4 \
  --include-parts --include-static-parts --sequence-normalize-surfaces \
  --copy-masks --require-masks --no-write-glb
micromamba run -n com4d python datasets/synthetic/physics/clean_border_frames.py \
  --manifest "$MANIFEST" --object-prefix asset_ --workers 4 --apply \
  --report "$REPORT" --backup-dir "$BACKUP_DIR"
