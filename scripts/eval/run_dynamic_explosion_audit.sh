#!/usr/bin/env bash
set -euo pipefail

REPO=/data/mseizde/com4d/COM4D
OUT_DIR=${COM4D_EXPLOSION_AUDIT_OUT:-/tmp/com4d_dynamic_explosion_audit}
LOG="$OUT_DIR/audit.log"
mkdir -p "$OUT_DIR"
cd "$REPO"

{
  echo "Read-only dynamic geometry explosion audit"
  echo "Five models; BEHAVE shared 9, Physics shared 60 (13 General + 47 camera-fit), all available DeformingThings4D sequences"
  micromamba run -n com4d-render python scripts/eval/audit_dynamic_explosions.py \
    --output-dir "$OUT_DIR" \
    "$@"
} 2>&1 | tee "$LOG"

echo "Audit log: $LOG"
