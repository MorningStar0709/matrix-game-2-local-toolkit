#!/bin/bash
# 第一次真对比：base（蒸馏档原版）vs merged（卡牌画风 LoRA 合并后），
# 同一批 init 图、同一 seed、同一套恒定动作协议。
#
#   Arm A  outputs/bench-base          13 动作 × PNG 图（beach/forest）
#   Arm B  outputs/bench-merged        同上，换 merged.safetensors
#   Arm C  outputs/bench-base-mirror   8 组对称序列 × PNG 图（scenario_consistency 专用）
#   Arm D  outputs/bench-merged-mirror 同上
#
# 规模说明：官方协议是 32 图 × 13 动作，这里取 beach/forest 两个场景。
# 预期数量由 _bench_items 根据实际 PNG 文件计算（跳过 .jpg 等其他格式）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=.venv/bin/python
MERGED="$ROOT/models/Matrix-Game-2.0/lora_card_style/merged.safetensors"
SCENES=beach,forest
mkdir -p "$ROOT/outputs"
STAGING="$(mktemp -d "$ROOT/outputs/.bench-stage-XXXXXX")"
cleanup() { rm -rf "$STAGING"; }
trap cleanup EXIT
BENCH_IMAGES="${BENCH_IMAGES:-${WORLDLAB_UPSTREAM:-$ROOT/upstream}/Matrix-Game-1/GameWorldScore/asset/init_image}"
BENCH_IMAGES="$(python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$BENCH_IMAGES")"

run() {  # run <out> <bench-mirror> <expected-plan> [extra args...]
    local out="$1" mirrors="$2" plan="$3"
    shift 3
    echo "=== $(date '+%H:%M:%S') start $* ==="
    if ! timeout 7200 "$PY" tools/run_interactive.py --bench --bench-scenes "$SCENES" \
        --bench-images "$BENCH_IMAGES" --no-preview --bench-mirror "$mirrors" \
        --bench-out "$STAGING/$out" "$@"; then
        echo "Benchmark arm $out failed" >&2
        return 1
    fi
    if ! "$PY" - "$STAGING/$out" "$plan" <<'PY'
import json
from pathlib import Path
import sys

out, plan_file = sys.argv[1:]
if not plan_file:
    raise SystemExit("BENCH_PLAN is required for benchmark output validation")
expected = set(json.loads(Path(plan_file).read_text(encoding="utf-8")))
actual = {path.name for path in Path(out).glob("*.mp4") if path.is_file()}
if actual != expected:
    raise SystemExit(
        f"Benchmark arm {Path(out).name} output mismatch: "
        f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}")
PY
    then
        echo "Benchmark arm $out failed output validation" >&2
        return 1
    fi
    echo "=== $(date '+%H:%M:%S') done $out ==="
}

PLAN_STD="$STAGING/expected-standard.json"
PLAN_MIRROR="$STAGING/expected-mirror.json"
"$PY" - "$SCENES" "$PLAN_STD" "$PLAN_MIRROR" "$BENCH_IMAGES" <<'PY'
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
from run_interactive import _bench_items

scenes, standard_file, mirror_file, bench_images = sys.argv[1:]
for mirrors, plan_file in ((0, standard_file), (8, mirror_file)):
    args = argparse.Namespace(
        bench_images=bench_images,
        bench_scenes=scenes, bench_actions=None, bench_mirror=mirrors, frames=12)
    plan = [f"{index:04d}_{name}.mp4" for index, name, _, _ in _bench_items(args)]
    Path(plan_file).write_text(json.dumps(plan), encoding="utf-8")
PY

run bench-base 0 "$PLAN_STD"
run bench-merged 0 "$PLAN_STD" --checkpoint "$MERGED"
run bench-base-mirror 8 "$PLAN_MIRROR"
run bench-merged-mirror 8 "$PLAN_MIRROR" --checkpoint "$MERGED"
python3 - "$ROOT/outputs" "$STAGING" <<'PY'
from pathlib import Path
import shutil
import sys

published, staged = map(Path, sys.argv[1:])
names = ("bench-base", "bench-merged", "bench-base-mirror", "bench-merged-mirror")
for name in names:
    target = published / name
    backup = target.with_name(target.name + ".previous")
    if backup.exists() or backup.is_symlink():
        raise SystemExit(f"Refusing to overwrite benchmark backup: {backup}")
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise SystemExit(f"Refusing to replace non-directory benchmark output: {target}")
moved = []
published_names = []
try:
    for name in names:
        target, backup = published / name, published / (name + ".previous")
        if target.exists():
            target.replace(backup)
            moved.append(name)
    for name in names:
        (staged / name).replace(published / name)
        published_names.append(name)
except BaseException:
    for name in reversed(published_names):
        target = published / name
        if target.exists():
            shutil.rmtree(target)
    for name in reversed(moved):
        target, backup = published / name, published / (name + ".previous")
        backup.replace(target)
    raise
for name in moved:
    backup = published / (name + ".previous")
    shutil.rmtree(backup)
PY
echo "ALL_DONE $(date '+%H:%M:%S')"
for d in bench-base bench-merged bench-base-mirror bench-merged-mirror; do
    echo "$d $(find "outputs/$d" -maxdepth 1 -type f -name '*.mp4' | wc -l)"
done
