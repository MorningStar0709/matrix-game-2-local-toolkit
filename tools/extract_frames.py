"""Extract three frames from a video into a horizontal contact sheet."""
import argparse
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path, help="input video")
    ap.add_argument("--output", type=Path, required=True, help="output contact-sheet PNG")
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        ims = []
        for frame in (0, 24, 48):
            out = Path(tmpdir) / f"frame_{frame}.png"
            result = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.video),
                 "-vf", f"select=eq(n\\,{frame})", "-vframes", "1", str(out)],
                capture_output=True, text=True)
            if result.returncode:
                ap.error(f"ffmpeg failed for frame {frame}: {result.stderr.strip()}")
            ims.append(Image.open(out).convert("RGB"))
        w, h = ims[0].size
        sheet = Image.new("RGB", (w * 3, h))
        for i, image in enumerate(ims):
            sheet.paste(image, (i * w, 0))
        sheet.save(args.output)
        print(args.output)


if __name__ == "__main__":
    main()
