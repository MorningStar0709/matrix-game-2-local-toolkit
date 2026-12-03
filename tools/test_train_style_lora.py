"""CPU unit tests for tools/train_style_lora.py (no GPU required).

Covers the pieces that can silently rot: action-cond geometry, image preprocessing,
the flow-matching corruption/target math against the upstream FlowMatchScheduler,
and LoRA injection into the real CausalWanModel class (tiny dims, same classes).
The GPU smoke run itself (loss must decrease) is the integration test, run via
tools/run-lora-smoke.sh.
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORLDLAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORLDLAB / "tools"))
sys.path.insert(0, str(Path(os.environ.get("WORLDLAB_UPSTREAM", WORLDLAB / "upstream")) / "Matrix-Game-2"))

import train_style_lora as tsl  # noqa: E402


class TestActionCond(unittest.TestCase):
    def test_length_and_values(self):
        cond = tsl.build_action_cond(keyboard="w", camera="l", num_latent_frames=15)
        n = tsl.action_cond_length(15)
        self.assertEqual(n, 57)
        self.assertEqual(cond["keyboard_cond"].shape, (1, 57, 4))
        self.assertEqual(cond["mouse_cond"].shape, (1, 57, 2))
        self.assertTrue(torch.all(cond["keyboard_cond"] == torch.tensor([1.0, 0, 0, 0])))
        self.assertTrue(torch.all(cond["mouse_cond"] == torch.tensor([0.0, 0.1])))

    def test_none_action_is_zero(self):
        cond = tsl.build_action_cond(keyboard="q", camera="u", num_latent_frames=6)
        self.assertEqual(tsl.action_cond_length(6), 21)
        self.assertTrue(torch.all(cond["keyboard_cond"] == 0))
        self.assertTrue(torch.all(cond["mouse_cond"] == 0))


class TestImagePrep(unittest.TestCase):
    def test_resizecrop_aspect(self):
        img = Image.new("RGB", (900, 1600), (128, 64, 32))
        cropped = tsl.resizecrop(img, 352, 640)
        # 900x1600 is taller than 352:640 -> crop to 900x495 (w x h)
        # upstream resizecrop uses a float crop box; PIL rounds, so height may be 495 or 496
        self.assertEqual(cropped.size[0], 900)
        self.assertIn(cropped.size[1], (495, 496))
        # 1600x900: h/w = 0.5625 > 352/640 = 0.55 -> first branch -> 1600x880
        wide = tsl.resizecrop(Image.new("RGB", (1600, 900)), 352, 640)
        self.assertEqual(wide.size, (1600, 880))

    def test_image_to_first_frame(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir) / "lora-test-img.png"
            Image.new("RGB", (800, 1200), (10, 200, 30)).save(tmp)
            t = tsl.image_to_first_frame(str(tmp))
            self.assertEqual(tuple(t.shape), (1, 3, 1, 352, 640))
            self.assertGreaterEqual(t.min().item(), -1.01)
            self.assertLessEqual(t.max().item(), 1.01)


class TestFlowMath(unittest.TestCase):
    def setUp(self):
        from utils.scheduler import FlowMatchScheduler
        self.sched = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        self.sched.set_timesteps(1000, training=True)

    def test_add_noise_matches_flow_formula(self):
        torch.manual_seed(0)
        x0 = torch.randn(4, 16, 4, 4)
        noise = torch.randn(4, 16, 4, 4)
        t = torch.tensor([1, 250, 500, 999])
        noisy = self.sched.add_noise(x0, noise, t)
        # sigma lookup exactly as the scheduler does it
        tid = torch.argmin((self.sched.timesteps.unsqueeze(0) - t.unsqueeze(1)).abs(), dim=1)
        sigma = self.sched.sigmas[tid].reshape(-1, 1, 1, 1)
        expected = (1 - sigma) * x0 + sigma * noise
        self.assertTrue(torch.allclose(noisy, expected, atol=1e-5))
        # velocity target v = noise - x0  <=>  noisy = x0 + sigma * v
        v = noise - x0
        self.assertTrue(torch.allclose(noisy, x0 + sigma * v, atol=1e-5))
        # near t=0 almost clean, near t=1000 almost noise
        self.assertLess((noisy[0] - x0[0]).abs().mean().item(), 0.05)
        self.assertLess((noisy[3] - noise[3]).abs().mean().item(), 0.05)


class TestLoraInjection(unittest.TestCase):
    def test_inject_into_real_causal_wan_model(self):
        from wan.modules.causal_model import CausalWanModel
        # tiny dims, same classes -> validates target_modules naming for real
        model = CausalWanModel.from_config(
            str(tsl.CONFIG_PATH), dim=64, ffn_dim=128, num_heads=2, num_layers=2,
            action_config={})
        n_train, n_params, frozen_ok = tsl.inject_lora(model, rank=8, alpha=16)
        self.assertTrue(frozen_ok, "base weights must be frozen")
        self.assertGreater(n_train, 0)
        self.assertGreater(n_params, 0)
        # every declared target must match at least one module
        names = {n for n, _ in model.named_modules()}
        for target in tsl.LORA_TARGETS:
            self.assertTrue(any(n.endswith("." + target) or n == target for n in names),
                            f"no module matches target {target}")
        # expected param count: 8 targets x 2 blocks x (A: r*in + B: out*r), in=out=dim
        expected = 8 * 2 * 2 * (8 * 64)
        self.assertAlmostEqual(n_params, expected, delta=int(expected * 0.02))
        # adapter is active
        self.assertIn("default", model.peft_config)
        del model


if __name__ == "__main__":
    unittest.main(verbosity=2)
