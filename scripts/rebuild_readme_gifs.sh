#!/usr/bin/env bash
# Rebuild the two README GIFs from the archived MP4s into a temporary directory.
#
# The original synthesis command for assets/interactive-demo.gif and
# assets/lora-ab.gif was not archived. This script reproduces the source
# segments, geometry, frame rate, frame count and duration that were verified
# against the shipped GIFs. It never writes into assets/.
# Requires GNU coreutils (realpath -m), ffmpeg and ffprobe.
#
# Usage: bash scripts/rebuild_readme_gifs.sh [OUT_DIR]
#   OUT_DIR defaults to a fresh temporary directory.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MEDIA="$ROOT/docs/assets/world-models-20261203/media"
OUT="${1:-$(mktemp -d)}"
ASSETS="$(realpath -m -- "$ROOT/assets")"
OUT_REAL="$(realpath -m -- "$OUT")"

case "$OUT_REAL" in
  "$ASSETS" | "$ASSETS"/*)
    printf 'refusing to write into %s\n' "$ASSETS" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT"

# interactive-demo.gif: first 4 s of the 33-latent-frame smoke video at 10 fps -> 40 frames.
ffmpeg -v error -y -t 4 -i "$MEDIA/demo-33f-smoke.mp4" \
  -filter_complex "[0:v]fps=10,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5" \
  -loop 0 "$OUT/interactive-demo.gif"

# lora-ab.gif: first 2 s of the base and LoRA A/B videos side by side at 10 fps -> 20 frames.
ffmpeg -v error -y -t 2 -i "$MEDIA/base-0000.mp4" -t 2 -i "$MEDIA/lora-0000.mp4" \
  -filter_complex "[0:v]fps=10[a];[1:v]fps=10[b];[a][b]hstack,split[c][d];[c]palettegen=stats_mode=diff[p];[d][p]paletteuse=dither=bayer:bayer_scale=5" \
  -loop 0 "$OUT/lora-ab.gif"

probe() {
  ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=width,height,nb_read_frames:format=duration \
    -of csv=p=0 "$1" | tr '\n' ' '
}

status=0
for name in interactive-demo lora-ab; do
  shipped=$(probe "$ROOT/assets/$name.gif")
  rebuilt=$(probe "$OUT/$name.gif")
  if [ "$shipped" = "$rebuilt" ]; then
    printf 'MATCH %-18s width,height,frames,duration = %s\n' "$name" "$rebuilt"
  else
    printf 'DIFF  %-18s shipped=[%s] rebuilt=[%s]\n' "$name" "$shipped" "$rebuilt"
    status=1
  fi
done
printf 'Rebuilt GIFs are in %s\n' "$OUT"
exit "$status"
