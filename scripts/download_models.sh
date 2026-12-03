#!/usr/bin/env bash
# Download only the public Matrix-Game 2.0 weights into this repository.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="Skywork/Matrix-Game-2.0"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<EOF
Usage: bash scripts/download_models.sh
Download $MODEL to models/Matrix-Game-2.0 using huggingface-cli.
Requires requirements/inference.txt (huggingface-hub[cli]).
EOF
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo "Unexpected arguments: $*" >&2
    exit 2
fi
if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "huggingface-cli not found; install requirements/inference.txt first." >&2
    exit 1
fi
huggingface-cli download "$MODEL" --local-dir "$ROOT/models/Matrix-Game-2.0"
