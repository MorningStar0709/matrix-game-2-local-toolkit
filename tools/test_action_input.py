"""交互动作输入解析的测试（stdlib unittest，无外部依赖）。

行为规格（tools/action_input.py: parse_action_line）：
- 单行输入，token 以空白/逗号/加号分隔
- keyboard token：w/s/a/d/q（别名 forward/back/left/right/none），可多选，one-hot 相或
- camera token：i/k/j/l/u（别名 camup/camdown/camleft/camright/camnone）
- 空行/纯空白 → 返回 None（调用方保持上一动作）
- 非法 token → ValueError，消息里带合法 token 列表
- 返回值：{"keyboard": [4 个 0/1], "mouse": [2 个 float]}，相机步长 0.1
"""
import unittest

from action_input import parse_action_line


class TestParseActionLine(unittest.TestCase):
    def test_single_keyboard(self):
        self.assertEqual(
            parse_action_line("w"),
            {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.0]},
        )
        self.assertEqual(
            parse_action_line("a"),
            {"keyboard": [0, 0, 1, 0], "mouse": [0.0, 0.0]},
        )

    def test_keyboard_and_camera_combined(self):
        self.assertEqual(
            parse_action_line("w l"),
            {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.1]},
        )
        self.assertEqual(
            parse_action_line("d j"),
            {"keyboard": [0, 0, 0, 1], "mouse": [0.0, -0.1]},
        )

    def test_keyboard_combo_ors(self):
        self.assertEqual(
            parse_action_line("w+a"),
            {"keyboard": [1, 0, 1, 0], "mouse": [0.0, 0.0]},
        )

    def test_no_move_tokens(self):
        self.assertEqual(
            parse_action_line("q u"),
            {"keyboard": [0, 0, 0, 0], "mouse": [0.0, 0.0]},
        )

    def test_aliases(self):
        self.assertEqual(
            parse_action_line("forward camright"),
            {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.1]},
        )
        self.assertEqual(
            parse_action_line("back, camup"),
            {"keyboard": [0, 1, 0, 0], "mouse": [0.1, 0.0]},
        )

    def test_empty_returns_none(self):
        self.assertIsNone(parse_action_line(""))
        self.assertIsNone(parse_action_line("   "))

    def test_invalid_token_raises(self):
        with self.assertRaises(ValueError) as ctx:
            parse_action_line("w x")
        msg = str(ctx.exception)
        self.assertIn("x", msg)
        self.assertIn("w", msg)  # 合法 token 列表在消息里


if __name__ == "__main__":
    unittest.main(verbosity=2)
