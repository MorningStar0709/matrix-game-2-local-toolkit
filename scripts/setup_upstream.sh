#!/usr/bin/env bash
# Clone the exact tested upstream revision, then apply patches/0001-worldlab-deviations.patch.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT="51913b2bfa78a6d54de912b8348b1d318f4d36e2"
REPO="https://github.com/SkyworkAI/Matrix-Game.git"
UPSTREAM_DIR="${WORLDLAB_UPSTREAM_DIR:-$ROOT/upstream}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<EOF
Usage: bash scripts/setup_upstream.sh
Clone $REPO at $COMMIT into upstream/ and apply patches/0001-worldlab-deviations.patch.
An existing upstream/ directory is refused; move it aside before rebuilding.
EOF
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo "Unexpected arguments: $*" >&2
    exit 2
fi
while [[ "$UPSTREAM_DIR" != "/" && "$UPSTREAM_DIR" == */ ]]; do
    UPSTREAM_DIR="${UPSTREAM_DIR%/}"
done
if [[ -e "$UPSTREAM_DIR" ]]; then
    echo "Refusing to overwrite existing $UPSTREAM_DIR; move it aside first." >&2
    exit 1
fi
TEMP_DIR="$(mktemp -d "${UPSTREAM_DIR}.tmp.XXXXXX")"
cleanup_temporary_clone() {
    if [[ -n "$TEMP_DIR" && -d "$TEMP_DIR" ]]; then
        rm -rf -- "$TEMP_DIR"
    fi
}
trap cleanup_temporary_clone EXIT
git clone --no-checkout "$REPO" "$TEMP_DIR"
git -C "$TEMP_DIR" checkout --detach "$COMMIT"
git -C "$TEMP_DIR" apply --check "$ROOT/patches/0001-worldlab-deviations.patch"
git -C "$TEMP_DIR" apply "$ROOT/patches/0001-worldlab-deviations.patch"
# -n never replaces a concurrently created target; -T prevents moving inside it.
mv -T -n -- "$TEMP_DIR" "$UPSTREAM_DIR"
if [[ -e "$TEMP_DIR" ]]; then
    echo "Refusing to overwrite concurrently created $UPSTREAM_DIR" >&2
    exit 1
fi
trap - EXIT
TEMP_DIR=""
echo "Upstream ready at $UPSTREAM_DIR ($COMMIT + patches/0001-worldlab-deviations.patch)."
