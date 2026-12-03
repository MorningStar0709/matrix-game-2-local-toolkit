"""A/B compare two interactive runs (same seed + same scripted actions).

Extracts frames from the two mp4s with ffmpeg, reports the per-frame mean
absolute difference (is the merged checkpoint actually changing the output?),
and writes a side-by-side strip: input | base | lora for a few frame indices.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "outputs" / "0000.png-base.mp4"
B = ROOT / "outputs" / "0000.png-lora.mp4"
IMG = ROOT / "upstream" / "Matrix-Game-2" / "demo_images" / "universal" / "0000.png"
OUT = ROOT / "outputs" / "ab-compare.png"


def frames(path: Path):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path),
                        "-vsync", "0", f"{td}/f%04d.png"], check=True)
        files = sorted(Path(td).glob("f*.png"))
        return [np.asarray(Image.open(f).convert("RGB")) for f in files]


def main():
    fa, fb = frames(A), frames(B)
    print(f"frames: base={len(fa)} lora={len(fb)} size={fa[0].shape}")
    n = min(len(fa), len(fb))
    diffs = [np.abs(fa[i].astype(np.int16) - fb[i].astype(np.int16)).mean() for i in range(n)]
    step = max(1, n // 12)
    print("per-frame mean|base-lora| (0-255): " +
          " ".join(f"{d:.1f}" for d in diffs[::step]))
    print(f"overall mean abs diff = {sum(diffs) / n:.2f}/255 "
          f"(0 => merged checkpoint changed nothing)")

    idx = [0, n // 3, 2 * n // 3, n - 1]
    src = np.asarray(Image.open(IMG).convert("RGB"))
    h, w = fa[0].shape[:2]
    cells = [Image.fromarray(src)]
    for i in idx:
        cells.append(Image.fromarray(fa[i]))
        cells.append(Image.fromarray(fb[i]))
    strip = Image.new("RGB", (w * len(cells), h))
    for c, cell in enumerate(cells):
        strip.paste(cell.resize((w, h)), (c * w, 0))
    strip.save(OUT)
    print(f"[save] {OUT}  columns: input | " +
          " | ".join(f"f{i} base/lora" for i in idx))


if __name__ == "__main__":
    main()
