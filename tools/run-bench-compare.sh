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
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=.venv/bin/python
MERGED="$ROOT/models/Matrix-Game-2.0/lora_card_style/merged.safetensors"
SCENES=beach,forest

run() {  # run <out> <expected-count> [extra args...]
    local out="$1" expected="$2" count
    shift 2
    echo "=== $(date '+%H:%M:%S') start $* ==="
    if ! timeout 7200 "$PY" tools/run_interactive.py --bench --bench-scenes "$SCENES" \
        --no-preview --bench-out "outputs/$out" "$@"; then
        echo "Benchmark arm $out failed" >&2
        return 1
    fi
    count=$(find "outputs/$out" -maxdepth 1 -type f -name '*.mp4' | wc -l)
    if [[ "$count" -ne "$expected" ]]; then
        echo "Benchmark arm $out produced $count MP4s, expected $expected" >&2
        return 1
    fi
    echo "=== $(date '+%H:%M:%S') done $out count=$count ==="
}

run bench-base 104
run bench-merged 104 --checkpoint "$MERGED"
run bench-base-mirror 168 --bench-mirror 8
run bench-merged-mirror 168 --bench-mirror 8 --checkpoint "$MERGED"
echo "ALL_DONE $(date '+%H:%M:%S')"
for d in bench-base bench-merged bench-base-mirror bench-merged-mirror; do
    echo "$d $(ls outputs/$d/*.mp4 2>/dev/null | wc -l)"
done
