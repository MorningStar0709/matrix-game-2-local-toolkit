#!/usr/bin/env bash
# Matrix-Game 2.0 推理入口（WorldLab）
# 用法: bash tools/run-inference.sh [num_output_frames] [img_path] [checkpoint]
set -euo pipefail
cd "$(dirname "$0")/.."

# Wan2.1_VAE.pth 与 CLIP .pth 是 2024 年的 legacy pickle；torch>=2.6 起
# torch.load 默认 weights_only=True 会 UnpicklingError。已实测（2026-11-20）。
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

PY="$(pwd)/.venv/bin/python"
MG="$(pwd)/upstream/Matrix-Game-2"
MODEL_DIR="$(pwd)/models/Matrix-Game-2.0"

FRAMES="${1:-21}"
IMG="${2:-$MG/demo_images/universal/0000.png}"
CKPT="${3:-$MODEL_DIR/base_distilled_model/base_distill.safetensors}"
VAE_DIR="$MODEL_DIR"   # VAE+CLIP 随 Matrix-Game-2.0 仓库根目录分发，无需 SkyReels 目录

[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }

# configs/distilled_model/universal 是相对路径，diffusers 按 CWD 解析，必须在仓库目录内跑
cd "$MG"

echo "checkpoint: $CKPT"
echo "frames: $FRAMES  image: $IMG"
exec $PY "$MG/inference.py" \
    --config_path "$MG/configs/inference_yaml/inference_universal.yaml" \
    --checkpoint_path "$CKPT" \
    --img_path "$IMG" \
    --output_folder "$(pwd)/outputs" \
    --num_output_frames "$FRAMES" \
    --seed 42 \
    --pretrained_model_path "$VAE_DIR"
