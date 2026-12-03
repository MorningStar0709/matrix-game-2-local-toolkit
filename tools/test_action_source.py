"""ActionSource 的测试：交互循环的动作源（脚本化/stdin 两种模式）。

规格（tools/run_interactive.py: ActionSource）：
- scripted 模式：按顺序发动作，耗尽后循环；每个动作原样打印
- stop/quit/exit：置 stop 标志并保持上一动作（让最后一块正常收尾）
- 空行：保持上一动作
- 非法输入：保持上一动作（由调用方打印警告，不抛异常）
- reader 可注入，测试不碰 stdin
"""
import unittest

from run_interactive import ActionSource


class TestActionSource(unittest.TestCase):
    def test_scripted_cycles(self):
        src = ActionSource("w l;w;a j")
        self.assertEqual(src.next_action(), {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.1]})
        self.assertEqual(src.next_action(), {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.0]})
        self.assertEqual(src.next_action(), {"keyboard": [0, 0, 1, 0], "mouse": [0.0, -0.1]})
        # 耗尽后循环回第一个
        self.assertEqual(src.next_action(), {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.1]})

    def test_stop_sets_flag_and_keeps_last(self):
        src = ActionSource("w;stop;w")
        src.next_action()
        self.assertFalse(src.stop)
        act = src.next_action()  # stop：保持 w
        self.assertTrue(src.stop)
        self.assertEqual(act, {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.0]})

    def test_empty_line_repeats_last(self):
        lines = iter(["w l", "", "d"])
        src = ActionSource(None, reader=lambda prompt="": next(lines))
        self.assertEqual(src.next_action()["mouse"], [0.0, 0.1])
        self.assertEqual(src.next_action()["keyboard"], [1, 0, 0, 0])  # 空行重复
        self.assertEqual(src.next_action()["keyboard"], [0, 0, 0, 1])  # d

    def test_invalid_keeps_last(self):
        lines = iter(["w", "xyz"])
        src = ActionSource(None, reader=lambda prompt="": next(lines))
        src.next_action()
        act = src.next_action()  # 非法 → 保持 w
        self.assertEqual(act, {"keyboard": [1, 0, 0, 0], "mouse": [0.0, 0.0]})

    def test_eof_acts_as_stop(self):
        def reader(prompt=""):
            raise EOFError
        src = ActionSource(None, reader=reader)
        src.next_action()
        self.assertTrue(src.stop)


if __name__ == "__main__":
    unittest.main(verbosity=2)
