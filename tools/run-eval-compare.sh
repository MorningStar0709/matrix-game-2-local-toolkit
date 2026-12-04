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
    echo "  EVAL_OUT  per-run results directory, replaced only on success (default: outputs/eval-compare)"
    echo "  WORK_DIR  base and merged video workspace (default: outputs)"
    exit 0
fi
WORK_DIR="${WORK_DIR:-$ROOT/outputs}"
OUT="${EVAL_OUT:-$WORK_DIR/eval-compare}"
NORMALIZED="$(python3 - "$WORK_DIR" "$OUT" <<'PY'
import fnmatch
from pathlib import Path
import sys

for label, value in (("WORK_DIR", sys.argv[1]), ("EVAL_OUT", sys.argv[2])):
    if "\n" in value or "\r" in value:
        raise SystemExit(f"Refusing path containing a newline: {label}={value!r}")

raw_work = Path(sys.argv[1]).expanduser()
raw_out = Path(sys.argv[2]).expanduser()
if raw_work.is_symlink():
    raise SystemExit(f"Refusing unsafe WORK_DIR (symlink): {sys.argv[1]}")
if raw_out.is_symlink():
    raise SystemExit(f"Refusing unsafe EVAL_OUT (symlink): {sys.argv[2]}")
work = raw_work.resolve()
out = raw_out.resolve()
for label, path in (("WORK_DIR", work), ("EVAL_OUT", out)):
    if "\n" in str(path) or "\r" in str(path):
        raise SystemExit(f"Refusing normalized path containing a newline: {label}={str(path)!r}")
unsafe = {Path("/"), Path.home().resolve(), work}
# The script's repository root is also never a disposable results directory.
script_root = Path.cwd().resolve()
unsafe.update(script_root.parents)
unsafe.add(script_root)
reserved_raw = {work / name for name in (
    "bench-base", "bench-merged", "bench-base-mirror", "bench-merged-mirror",
    "bench-base-scen", "bench-merged-scen")}
reserved_raw.update(work.glob("bench-*-mirror"))
reserved_raw.update(work.glob("bench-*-scen"))
if any(path.is_symlink() for path in reserved_raw):
    raise SystemExit(f"Refusing unsafe EVAL_OUT (reserved input is a symlink): {sys.argv[2]}")
reserved = {path.resolve() for path in reserved_raw}
for candidate in (out, *out.parents):
    if candidate.parent == work and any(
            fnmatch.fnmatchcase(candidate.name, pattern)
            for pattern in ("bench-*-mirror", "bench-*-scen")):
        reserved.add(candidate)
if (out in unsafe or out in work.parents or not out.name
        or out.name in (".", "..")
        or any(out == path or path in out.parents for path in reserved)):
    raise SystemExit(f"Refusing unsafe EVAL_OUT: {sys.argv[2]}")
if out.exists() and (out.is_symlink() or not out.is_dir()):
    raise SystemExit(f"Refusing unsafe EVAL_OUT (not a directory): {sys.argv[2]}")
print(work)
print(out)
PY
)"
mapfile -t NORMALIZED_PATHS <<< "$NORMALIZED"
WORK_DIR="${NORMALIZED_PATHS[0]}"
OUT="${NORMALIZED_PATHS[1]}"
mkdir -p "$WORK_DIR"
mkdir -p "$(dirname "$OUT")"
RUN_OUT="$(mktemp -d "$(dirname "$OUT")/.worldlab-eval.XXXXXX")"
cleanup() { rm -rf "$RUN_OUT"; }
trap cleanup EXIT

VISUAL=temporal_consistency,aesthetic_quality,imaging_quality,motion_smoothness

eval_arm() {  # eval_arm < videos_dir > < dims > <tag>
    echo "=== $(date '+%H:%M:%S') eval $3 ($2) on $1 ==="
    if ! EVAL_OUT="$RUN_OUT/$3" bash tools/run_eval.sh "$1" "$2"; then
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

python3 - "$RUN_OUT" <<'PY'
import json, math
from pathlib import Path
import sys

out = sys.argv[1]
expected = {
    "base-visual": {"temporal_consistency", "aesthetic_quality",
                    "imaging_quality", "motion_smoothness"},
    "merged-visual": {"temporal_consistency", "aesthetic_quality",
                      "imaging_quality", "motion_smoothness"},
    "base-action": {"action_control"},
    "merged-action": {"action_control"},
    "base-scenario": {"scenario_consistency"},
    "merged-scenario": {"scenario_consistency"},
}
rows = {}
for tag, metrics in expected.items():
    files = list(Path(out, tag).glob("*_eval_results.json"))
    if len(files) != 1:
        raise SystemExit(
            f"No fresh valid result for {tag}: expected exactly one result JSON, found {len(files)}")
    try:
        with open(files[0], encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"No fresh valid result for {tag}: {exc}") from exc
    if not isinstance(data, dict) or set(data) != metrics:
        raise SystemExit(
            f"No fresh valid result for {tag}: expected metrics {sorted(metrics)}, got {sorted(data) if isinstance(data, dict) else data}")
    for key, value in data.items():
        if not isinstance(value, list) or not value:
            raise SystemExit(f"No fresh valid result for {tag}: empty or invalid {key}")
        summary = value[0]
        numbers = summary if isinstance(summary, list) else [summary]
        if not numbers or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool)
                and (not isinstance(x, float) or math.isfinite(x))
                for x in numbers):
            raise SystemExit(f"No fresh valid result for {tag}: invalid metric {key}")
        val = " / ".join(f"{x:.4f}" for x in numbers)
        rows.setdefault(key, {})[tag] = val

for key in sorted(rows):
    print(f"{key:22s} " + "  ".join(
        f"{tag}={rows[key].get(tag, '-')}" for tag in sorted(rows[key])))
PY
python3 - "$OUT" "$RUN_OUT" <<'PY'
from pathlib import Path
import shutil
import sys

out, staged = map(Path, sys.argv[1:])
backup = out.with_name(out.name + ".previous")
if backup.exists() or backup.is_symlink():
    raise SystemExit(f"Refusing to overwrite evaluation backup: {backup}")
had_previous = out.exists()
if had_previous:
    if out.is_symlink() or not out.is_dir():
        raise SystemExit(f"Refusing unsafe EVAL_OUT (not a directory): {out}")
    out.replace(backup)
try:
    staged.replace(out)
except BaseException:
    if had_previous and not out.exists():
        backup.replace(out)
    raise
if had_previous:
    shutil.rmtree(backup)
PY
trap - EXIT
echo "EVAL_ALL_DONE $(date '+%H:%M:%S')"
