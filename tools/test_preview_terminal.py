import io
import os
import unittest

import numpy as np

from preview_terminal import render_frame, render_file, show, show_file


def synth(h=64, w=128):
    r = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    g = np.tile(np.linspace(255, 0, h, dtype=np.uint8)[:, None], (1, w))
    return np.stack([r, g, np.full((h, w), 127, np.uint8)], axis=2)


class TestRenderFrame(unittest.TestCase):
    def test_line_count_matches_aspect(self):
        out = render_frame(synth(64, 128), cols=96)  # rows = 96*64/128/2 = 24
        self.assertEqual(len(out.split("\n")), 24)

    def test_every_line_has_reset_and_half_block(self):
        out = render_frame(synth(32, 64), cols=32)
        for line in out.split("\n"):
            self.assertTrue(line.endswith("\x1b[0m"))
            self.assertIn("\u2580", line)
            self.assertIn("\x1b[38;2;", line)
            self.assertIn("\x1b[48;2;", line)

    def test_tiny_image_keeps_aspect(self):
        # 1x1 图按 cols=8 渲染：8 px 宽 → 8 px 高 → 4 行（每字符 2 px 高）
        out = render_frame(synth(1, 1), cols=8)
        self.assertEqual(len(out.split("\n")), 4)

    def test_bad_shape_raises(self):
        with self.assertRaises(ValueError):
            render_frame(np.zeros((4, 4), np.uint8))

    def test_float_input_accepted(self):
        out = render_frame(synth(8, 16).astype(np.float32), cols=8)
        self.assertIn("\u2580", out)


class TestFitCols(unittest.TestCase):
    def test_short_terminal_narrows(self):
        import shutil
        import preview_terminal
        orig = shutil.get_terminal_size
        shutil.get_terminal_size = lambda: os.terminal_size((80, 12))
        try:
            # 12 行终端 → max_rows=9；352×640 帧在 96 列要 26 行 → 必须收窄
            cols = preview_terminal._fit_cols(synth(352, 640), 96)
            rows = round(cols * 352 / 640 / 2)
            self.assertLessEqual(rows, 9)
            self.assertLess(cols, 96)
        finally:
            shutil.get_terminal_size = orig

    def test_tall_terminal_keeps_cols(self):
        import shutil
        import preview_terminal
        orig = shutil.get_terminal_size
        shutil.get_terminal_size = lambda: os.terminal_size((80, 60))
        try:
            self.assertEqual(preview_terminal._fit_cols(synth(352, 640), 96), 96)
        finally:
            shutil.get_terminal_size = orig


class TestShowGate(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_show_file_gate(self):
        from PIL import Image
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            p = str(Path(tmpdir) / "preview-test2.png")
            Image.fromarray(synth(16, 32)).save(p)
            os.environ.pop("MG_FORCE_PREVIEW", None)
            os.environ.pop("MG_NO_PREVIEW", None)
            self.assertFalse(show_file(p, out=io.StringIO()))
            os.environ["MG_FORCE_PREVIEW"] = "1"
            buf = io.StringIO()
            self.assertTrue(show_file(p, cols=16, out=buf))
            self.assertIn("\x1b[2J", buf.getvalue())

    def test_non_tty_returns_false_without_force(self):
        os.environ.pop("MG_FORCE_PREVIEW", None)
        os.environ.pop("MG_NO_PREVIEW", None)
        # 测试进程 stdout 不是 tty
        self.assertFalse(show(synth(16, 32), out=io.StringIO()))

    def test_force_env_renders_to_stringio(self):
        os.environ["MG_FORCE_PREVIEW"] = "1"
        buf = io.StringIO()
        self.assertTrue(show(synth(16, 32), cols=16, out=buf))
        self.assertIn("\u2580", buf.getvalue())
        self.assertIn("\x1b[2J", buf.getvalue())  # 清屏序列


class TestRenderFile(unittest.TestCase):
    def test_render_png(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmpdir:
            p = str(Path(tmpdir) / "preview-test.png")
            Image.fromarray(synth(48, 96)).save(p)
            out = render_file(p, cols=24)
            self.assertEqual(len(out.split("\n")), 24 * 48 / 96 / 2)


if __name__ == "__main__":
    unittest.main()
