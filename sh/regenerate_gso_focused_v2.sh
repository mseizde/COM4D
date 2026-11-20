#!/usr/bin/env bash
set -euo pipefail
cd /data/mseizde/com4d/COM4D
export PYTHONPATH=/data/mseizde/com4d/kubric${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
raw=/mnt/mocap_b/work/com4d/datasets/processed/physics/raw_kubric_gso_300_v2_focused
processed=/mnt/mocap_b/work/com4d/datasets/processed/physics/processed_kubric_gso_300_v2_focused
manifest=/data/mseizde/com4d/COM4D/dataset_json/physics_kubric_gso_300_v2_focused_masks_clean.json
micromamba run -n com4d python datasets/synthetic/physics/generate_kubric_gso_physics_dataset.py \
  --focused-v2 --skip-existing --output-root "$raw" \
  --asset-cache-dir /mnt/mocap_b/work/com4d/datasets/processed/physics/raw_kubric_gso_300_v1/_kubric_asset_cache \
  --num-frames 48 --resolution 1024 --samples 32 --engine BLENDER_EEVEE \
  --blender-bin /data/mseizde/com4d/tools/blender-3.6.5-linux-x64/blender
micromamba run -n com4d python datasets/synthetic/physics/preprocess_physics_outputs.py \
  --input-root "$raw" --output-root "$processed" --json-output "$manifest" \
  --num-points 65536 --sphere-subdivisions 4 --workers 4 \
  --include-parts --include-static-parts --sequence-normalize-surfaces \
  --copy-masks --require-masks --no-write-glb
micromamba run -n com4d python datasets/synthetic/physics/clean_border_frames.py \
  --manifest "$manifest" --object-prefix asset_ --workers 4 --apply \
  --report /data/mseizde/com4d/COM4D/dataset_json/physics_kubric_gso_300_v2_focused_masks_clean_report.json \
  --backup-dir /data/mseizde/com4d/outputs/data_cleanup
