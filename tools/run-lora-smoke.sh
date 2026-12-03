#!/usr/bin/env bash
# LoRA fine-tuning smoke runner: trains + samples VRAM every 2s.
# Usage: bash tools/run-lora-smoke.sh [extra args for train_style_lora.py]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
# derive the log dir from --out (default outputs/lora-smoke) so parallel runs don't clobber each other
OUT="outputs/lora-smoke"
prev=""
for a in "$@"; do
  if [ "$prev" = "--out" ]; then OUT="$a"; fi
  prev="$a"
done
mkdir -p "$OUT"
: > "$OUT/vram-lora.log"
( while true; do
    nvidia-smi --query-gpu=memory.used,memory.total,power.draw,clocks.sm --format=csv,noheader >> "$OUT/vram-lora.log" 2>/dev/null || break
    sleep 2
  done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
.venv/bin/python tools/train_style_lora.py "$@" 2>&1 | tee "$OUT/lora-smoke-run.log"
