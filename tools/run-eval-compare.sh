#!/bin/bash
# 对比评测：base vs merged-LoRA，4 个视觉/时序维度 + action_control + scenario_consistency。
#
#   Arm A  outputs/bench-base          91 段动作视频 → 5 维
#   Arm B  outputs/bench-merged        91 段动作视频 → 5 维
#   Arm C  bench-base-mirror 里的 Mirror_*    → scenario_consistency
#   Arm D  bench-merged-mirror 里的 Mirror_*  → scenario_consistency
#
# mirror 目录里混着 91 段动作视频（--bench-mirror 是「额外」生成），
# scenario_consistency 只看 Mirror_*，先滤出来。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: EVAL_OUT=<dir> WORK_DIR=<dir> $0"
    echo "  EVAL_OUT  evaluation results directory (default: outputs/eval-compare)"
    echo "  WORK_DIR  base and merged video workspace (default: outputs)"
    exit 0
fi
WORK_DIR="${WORK_DIR:-$ROOT/outputs}"
OUT="${EVAL_OUT:-$WORK_DIR/eval-compare}"
mkdir -p "$OUT" "$WORK_DIR"

VISUAL=temporal_consistency,aesthetic_quality,imaging_quality,motion_smoothness

eval_arm() {  # eval_arm < videos_dir > < dims > < tag >
    echo "=== $(date '+%H:%M:%S') eval $3 ($2) on $1 ==="
    if ! EVAL_OUT="$OUT/$3" bash tools/run_eval.sh "$1" "$2"; then
        echo "Evaluation arm $3 failed" >&2
        return 1
    fi
    echo "=== $(date '+%H:%M:%S') done $3 ==="
}

eval_arm "$WORK_DIR/bench-base"   "$VISUAL" base-visual
eval_arm "$WORK_DIR/bench-merged" "$VISUAL" merged-visual
eval_arm "$WORK_DIR/bench-base"   "action_control" base-action
eval_arm "$WORK_DIR/bench-merged" "action_control" merged-action

for arm in base merged; do
    src="$WORK_DIR/bench-$arm-mirror"
    dst="$WORK_DIR/bench-$arm-scen"
    if [[ ! -d "$src" ]]; then
        echo "Missing mirror directory: $src" >&2
        exit 1
    fi
    mkdir -p "$dst"
    n=0
    for f in "$src"/*_Mirror_*.mp4; do
        [ -e "$f" ] || continue
        if ! cp "$f" "$dst/"; then
            echo "Failed to filter mirror video: $f" >&2
            exit 1
        fi
        n=$((n+1))
    done
    echo "mirror filter $arm: $n videos"
    eval_arm "$dst" "scenario_consistency" "$arm-scenario"
done

python3 - "$OUT" <<'PY'
import json, glob, os, sys
out = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(out, "*", "*_eval_results.json"))):
    tag = os.path.basename(os.path.dirname(f))
    d = json.load(open(f))
    for k, v in d.items():
        val = v[0]
        if isinstance(val, list):
            val = " / ".join(f"{x:.4f}" for x in val)
        else:
            val = f"{val:.4f}"
        rows.setdefault(k, {})[tag] = val
for k in sorted(rows):
    print(f"{k:22s} " + "  ".join(f"{t}={rows[k].get(t,'-')}" for t in sorted(rows[k])))
PY
echo "EVAL_ALL_DONE $(date '+%H:%M:%S')"
