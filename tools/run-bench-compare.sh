#!/bin/bash
# 第一次真对比：base（蒸馏档原版）vs merged（卡牌画风 LoRA 合并后），
# 同一批 init 图、同一 seed、同一套恒定动作协议。
#
#   Arm A  outputs/bench-base          13 动作 × 8 图（beach/forest）
#   Arm B  outputs/bench-merged        同上，换 merged.safetensors
#   Arm C  outputs/bench-base-mirror   8 组对称序列 × 8 图（scenario_consistency 专用）
#   Arm D  outputs/bench-merged-mirror 同上
#
# 规模说明：官方协议是 32 图 × 13 动作，这里取 2 场景 × 4 图 = 8 图的子集
# （每个动作 8 个样本），先把链路与量级跑出来，全协议后续再上。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=.venv/bin/python
MERGED="$ROOT/models/Matrix-Game-2.0/lora_card_style/merged.safetensors"
SCENES=beach,forest

run() {  # run <out> [extra args...]
    echo "=== $(date '+%H:%M:%S') start $* ==="
    timeout 7200 $PY tools/run_interactive.py --bench --bench-scenes $SCENES \
        --no-preview --bench-out "outputs/$1" "${@:2}"
    echo "=== $(date '+%H:%M:%S') done $1 rc=$? count=$(ls outputs/$1/*.mp4 2>/dev/null | wc -l) ==="
}

run bench-base
run bench-merged --checkpoint "$MERGED"
run bench-base-mirror --bench-mirror 8
run bench-merged-mirror --bench-mirror 8 --checkpoint "$MERGED"
echo "ALL_DONE $(date '+%H:%M:%S')"
for d in bench-base bench-merged bench-base-mirror bench-merged-mirror; do
    echo "$d $(ls outputs/$d/*.mp4 2>/dev/null | wc -l)"
done
