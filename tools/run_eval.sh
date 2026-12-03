#!/bin/bash
# GameWorldScore 评测包装器：修好官方两处「跑不起来」再跑。
#
#   用法：tools/run_eval.sh <videos_dir> <dim1,dim2,...> [模式 GameWorld|GameWorld_custom]
#
# 修的两处（都是官方仓库自身的不一致，不是我们的环境问题）：
# 1) GameWorld_full_info.json 模板缺 temporal_consistency 与 action_control 两项，
#    而官方 scripts/evaluate_Matrix.sh 的七维清单包含它们——GameWorld 模式下这两维
#    的 video_list 为空，temporal_consistency 除零崩、action_control 抛
#    "No video path provided."。这里改用补过的 tools/bench_full_info.json
#    （--full_json_dir 指向它，不动上游文件）。
# 2) IDM 的 lib.* 是绝对 import，需要 GameWorld/third_party/IDM 在 PYTHONPATH 上。
#
# 环境：.venv-bench（py3.10 + torch 2.14.1+cu130 + requirements.txt 全量）。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GWS="$ROOT/upstream/Matrix-Game-1/GameWorldScore"
VIDEOS="${1:?用法: tools/run_eval.sh <videos_dir> <dims> [mode]}"
DIMS="${2:?维度列表，逗号分隔}"
MODE="${3:-GameWorld}"
OUT="${EVAL_OUT:-$GWS/evaluation_results}"

cd "$GWS"
PYTHONPATH="$GWS/GameWorld/third_party/IDM:$GWS" \
  "$ROOT/.venv-bench/bin/python" evaluate.py \
    --videos_path "$VIDEOS" \
    --dimension ${DIMS//,/ } \
    --mode "$MODE" \
    --full_json_dir "$ROOT/tools/bench_full_info.json" \
    --output_path "$OUT" 2>&1 | grep -vE "^\s*[0-9]+%\|" | grep -v "iB/s\]$"
