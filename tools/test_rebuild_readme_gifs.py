"""Regression tests for scripts/rebuild_readme_gifs.sh assets protection."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_REL = Path("scripts/rebuild_readme_gifs.sh")
GIF_NAMES = ("interactive-demo.gif", "lora-ab.gif")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestRebuildGifsFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "scripts").mkdir()
        shutil.copy2(ROOT / SCRIPT_REL, self.root / SCRIPT_REL)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        for name in GIF_NAMES:
            (self.assets / name).write_bytes(f"shipped-{name}".encode())
        media = self.root / "docs/assets/world-models-20261203/media"
        media.mkdir(parents=True)
        for name in ("demo-33f-smoke.mp4", "base-0000.mp4", "lora-0000.mp4"):
            (media / name).write_bytes(b"fake video")

        self.bin = self.root / "bin"
        self.bin.mkdir()
        ffmpeg = self.bin / "ffmpeg"
        ffmpeg.write_text(
            "#!/bin/sh\n"
            "for last do :; done\n"
            "printf 'rebuilt\\n' > \"$last\"\n",
            encoding="utf-8",
        )
        ffmpeg.chmod(0o755)
        self.write_ffprobe("printf '640,360,40,4.0\\n'\n")
        self.env = dict(
            os.environ,
            PATH=f"{self.bin}:{os.environ['PATH']}",
            PWD=str(self.root),
        )

    def write_ffprobe(self, body):
        ffprobe = self.bin / "ffprobe"
        ffprobe.write_text(
            "#!/bin/sh\n"
            "for last do :; done\n" + body,
            encoding="utf-8",
        )
        ffprobe.chmod(0o755)

    def snapshot_assets(self):
        entries = {}
        for path in sorted(self.assets.rglob("*")):
            rel = str(path.relative_to(self.assets))
            entries[rel] = "dir" if path.is_dir() else digest(path)
        return entries

    def run_script(self, out_arg=None):
        command = ["bash", str(self.root / SCRIPT_REL)]
        if out_arg is not None:
            command.append(out_arg)
        return subprocess.run(
            command,
            cwd=str(self.root),
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_refuses_paths_resolving_into_assets_without_side_effects(self):
        (self.root / "link-to-assets").symlink_to("assets")
        cases = (
            "assets",
            "assets/",
            "./assets",
            "docs/../assets",
            str(self.assets),
            f"{self.assets}/",
            str(self.assets / "sub"),
            "link-to-assets",
            "link-to-assets/sub",
        )
        for out_arg in cases:
            with self.subTest(out_arg=out_arg):
                before = self.snapshot_assets()
                result = self.run_script(out_arg)
                self.assertEqual(
                    result.returncode,
                    2,
                    f"expected refusal for {out_arg!r}: "
                    f"stdout={result.stdout!r} stderr={result.stderr!r}",
                )
                self.assertIn("refusing to write into", result.stderr)
                self.assertEqual(self.snapshot_assets(), before)

    def test_rebuilds_to_separate_output_directory_and_reports_match(self):
        out_dir = self.root / "out"
        before = self.snapshot_assets()
        result = self.run_script(str(out_dir))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("MATCH", result.stdout)
        for name in GIF_NAMES:
            self.assertTrue((out_dir / name).is_file())
        self.assertEqual(self.snapshot_assets(), before)

    def test_reports_diff_with_nonzero_exit(self):
        self.write_ffprobe(
            "case \"$last\" in\n"
            "  */assets/*) printf '1\\n' ;;\n"
            "  *) printf '2\\n' ;;\n"
            "esac\n"
        )
        out_dir = self.root / "out"
        before = self.snapshot_assets()
        result = self.run_script(str(out_dir))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("DIFF", result.stdout)
        self.assertEqual(self.snapshot_assets(), before)

    def test_defaults_to_temporary_output_directory(self):
        before = self.snapshot_assets()
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("MATCH", result.stdout)
        self.assertEqual(self.snapshot_assets(), before)
        marker = "Rebuilt GIFs are in "
        out_dir = next(
            line[len(marker):] for line in result.stdout.splitlines()
            if line.startswith(marker)
        )
        self.addCleanup(shutil.rmtree, out_dir, True)
        self.assertNotEqual(Path(out_dir).resolve(), self.assets.resolve())
        for name in GIF_NAMES:
            self.assertTrue((Path(out_dir) / name).is_file())


class TestRebuildGifsInRepository(unittest.TestCase):
    def test_relative_assets_argument_is_refused_and_assets_untouched(self):
        gifs = [ROOT / "assets" / name for name in GIF_NAMES]
        before = {path: digest(path) for path in gifs}
        with tempfile.TemporaryDirectory() as tmp:
            shim_dir = Path(tmp)
            # No-op shims ensure a missed guard cannot rewrite published GIFs
            # even while this regression test is red.
            for name, output in (("ffmpeg", ""), ("ffprobe", "0\\n")):
                shim = shim_dir / name
                shim.write_text(
                    f"#!/bin/sh\nprintf '{output}'\n", encoding="utf-8"
                )
                shim.chmod(0o755)
            env = dict(os.environ, PATH=f"{shim_dir}:{os.environ['PATH']}")
            result = subprocess.run(
                ["bash", "scripts/rebuild_readme_gifs.sh", "assets"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual({path: digest(path) for path in gifs}, before)
        status = subprocess.run(
            ["git", "status", "--short", "assets/"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(status.stdout, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
