"""tools/bench_actions.py 的 CPU 单测（stdlib unittest，不需要 GPU）。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from bench_actions import (
    CAM_VALUE,
    SUPPORTED_ACTIONS,
    action_cond,
    bench_cond,
)


class TestActionCond(unittest.TestCase):
    def test_single_button_actions(self):
        cases = {
            "forward": ([1, 0, 0, 0], [0.0, 0.0]),
            "left": ([0, 0, 1, 0], [0.0, 0.0]),
            "right": ([0, 0, 0, 1], [0.0, 0.0]),
            "camera_l": ([0, 0, 0, 0], [0.0, -CAM_VALUE]),
            "camera_r": ([0, 0, 0, 0], [0.0, CAM_VALUE]),
        }
        for action, (kb, mouse) in cases.items():
            with self.subTest(action=action):
                self.assertEqual(action_cond(action), (kb, mouse))

    def test_combined_actions(self):
        self.assertEqual(action_cond("forward_left")[0], [1, 0, 1, 0])
        self.assertEqual(action_cond("forward_right")[0], [1, 0, 0, 1])
        self.assertEqual(action_cond("forward_camera_l")[0], [1, 0, 0, 0])
        self.assertEqual(action_cond("forward_camera_l")[1], [0.0, -CAM_VALUE])
        self.assertEqual(action_cond("left_camera_r")[0], [0, 0, 1, 0])
        self.assertEqual(action_cond("right_camera_r")[1], [0.0, CAM_VALUE])

    def test_unsupported_actions_raise(self):
        for action in ("jump", "attack", "back", "jump_attack", "camera_up", ""):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    action_cond(action)

    def test_supported_list_matches_expected_count(self):
        # 上游 Bench_actions_universal 启用子集：3 单键 + 2 组合 + 2 相机 + 6 键×相机
        self.assertEqual(len(SUPPORTED_ACTIONS), 13)


class TestBenchCond(unittest.TestCase):
    def test_length_follows_latent_frames(self):
        for frames, expected in ((1, 1), (2, 5), (12, 45), (21, 81)):
            with self.subTest(frames=frames):
                cond = bench_cond("forward", frames)
                self.assertEqual(cond["keyboard"].shape, (expected, 4))
                self.assertEqual(cond["mouse"].shape, (expected, 2))

    def test_cond_is_constant_across_the_video(self):
        cond = bench_cond("forward_camera_l", 12)
        kb, mouse = action_cond("forward_camera_l")
        self.assertTrue(torch.equal(cond["keyboard"], torch.tensor([kb] * 45)))
        self.assertTrue(torch.equal(cond["mouse"], torch.tensor([mouse] * 45)))

    def test_dtype_and_device(self):
        cond = bench_cond("left", 6)
        self.assertEqual(cond["keyboard"].dtype, torch.float32)
        self.assertEqual(cond["mouse"].dtype, torch.float32)
        self.assertEqual(cond["keyboard"].device.type, "cpu")

    def test_values_are_zero_or_one_for_keyboard(self):
        cond = bench_cond("forward_right", 21)
        self.assertTrue(((cond["keyboard"] == 0) | (cond["keyboard"] == 1)).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
