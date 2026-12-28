"""Public-release portability checks; runnable with Python's standard library."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
# Join fragments so this test does not itself contain the forbidden literals,
# including the local account name.
PRIVATE_MARKERS = (
    "/" + "/".join(("home", "".join(("sky", "ler")))),
    "/" + "/".join(("tmp", "opencode")),
    "~/" + "Work" + "Place",
    "-".join(("holo", "card", "site")),
)
PUBLIC_ROOTS = ("tools", "scripts", "patches", "requirements", "assets", "docs")
PUBLIC_FILES = (
    "Makefile", "README.md", "README.zh-CN.md", "LICENSE", "NOTICE", ".gitignore",
    "CITATION.cff", ".zenodo.json",
)
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov", ".avi", ".mkv",
    ".pdf", ".safetensors", ".pt", ".pth", ".bin", ".ico", ".woff", ".woff2",
}


def public_text_files(root):
    """Yield candidate public text files, skipping VCS, caches and binary media."""
    for name in PUBLIC_ROOTS:
        directory = root / name
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if (not path.is_file() or ".git" in path.parts
                    or "__pycache__" in path.parts
                    or path.suffix.lower() in BINARY_SUFFIXES):
                continue
            yield path
    for name in PUBLIC_FILES:
        path = root / name
        if path.is_file():
            yield path


class TestPortability(unittest.TestCase):
    def assert_no_private_paths(self, root):
        leaks = []
        for path in public_text_files(root):
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for marker in PRIVATE_MARKERS:
                if marker in text:
                    leaks.append(f"{path.relative_to(root)} contains {marker}")
        self.assertEqual(leaks, [], "Private-path leaks:\n" + "\n".join(leaks))

    def test_public_roots_have_no_private_paths(self):
        self.assert_no_private_paths(ROOT)

    def test_scan_covers_every_public_root_and_skips_binary_media(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for name in PUBLIC_ROOTS:
                (root / name).mkdir()
            for name in PUBLIC_FILES:
                (root / name).write_text("clean", encoding="utf-8")
            (root / "docs" / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            self.assert_no_private_paths(root)
            leaked = [(root / name / "sample.txt") for name in PUBLIC_ROOTS]
            leaked.extend(root / name for name in PUBLIC_FILES)
            for path in leaked:
                path.write_text(PRIVATE_MARKERS[0], encoding="utf-8")
            ignored = [root / ".git" / "config", root / "tools" / "__pycache__" / "cached.py"]
            for path in ignored:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(PRIVATE_MARKERS[0], encoding="utf-8")
            with self.assertRaises(AssertionError) as caught:
                self.assert_no_private_paths(root)
            message = str(caught.exception)
            for path in leaked:
                self.assertIn(str(path.relative_to(root)), message)
            self.assertNotIn("image.png", message)

    def test_training_requires_explicit_images(self):
        text = (ROOT / "tools" / "train_style_lora.py").read_text(encoding="utf-8")
        self.assertNotIn("DEFAULT_IMAGES", text)
        self.assertIn('"--images"', text)
        self.assertIn("required=True", text)

    def test_eval_compare_output_is_configurable(self):
        text = (ROOT / "tools" / "run-eval-compare.sh").read_text(encoding="utf-8")
        self.assertTrue("EVAL_OUT" in text or "OUT_DIR" in text)
        self.assertIn("WORK_DIR", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
