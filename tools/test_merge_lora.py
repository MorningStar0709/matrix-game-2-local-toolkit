"""CPU unit tests for tools/merge_lora.py (no GPU required).

Covers the merge path that turns a trained LoRA adapter into a plain checkpoint
the inference pipeline can load: the merge math (weight delta == scaling * B@A),
the adapter load round-trip through peft's set_peft_model_state_dict, and the
post-merge state_dict shape (no lora keys, original key names preserved).
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

WORLDLAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORLDLAB / "tools"))
sys.path.insert(0, str(Path(os.environ.get("WORLDLAB_UPSTREAM", WORLDLAB / "upstream")) / "Matrix-Game-2"))

import merge_lora as ml  # noqa: E402
import train_style_lora as tsl  # noqa: E402


def tiny_model():
    from wan.modules.causal_model import CausalWanModel
    return CausalWanModel.from_config(
        str(tsl.CONFIG_PATH), dim=64, ffn_dim=128, num_heads=2, num_layers=2,
        action_config={})


class TestUpstreamResolution(unittest.TestCase):
    def test_merge_uses_configured_upstream(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env = dict(os.environ, WORLDLAB_UPSTREAM=tmpdir, PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run(
                [sys.executable, "-c",
                 "import sys, merge_lora; print(merge_lora.tsl.UPSTREAM); print(sys.path[0])"],
                cwd=WORLDLAB / "tools", env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            resolved, inserted = result.stdout.strip().splitlines()
            self.assertEqual(resolved, str(Path(tmpdir) / "Matrix-Game-2"))
            self.assertEqual(inserted, resolved)


class TestMergeMath(unittest.TestCase):
    def test_fuse_writes_scaled_BA_into_base_weight(self):
        torch.manual_seed(0)
        model = tiny_model()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        tsl.inject_lora(model, rank=8, alpha=16)  # scaling = alpha/r = 2
        # deterministic adapter weights on one target
        target = "blocks.0.self_attn.q"
        a = torch.linspace(-0.05, 0.05, 8 * 64).reshape(8, 64)
        b = torch.linspace(0.02, -0.02, 64 * 8).reshape(64, 8)
        module = dict(model.named_modules())[target]
        module.lora_A["default"].weight.data.copy_(a)
        module.lora_B["default"].weight.data.copy_(b)
        expected_delta = (16 / 8) * (b @ a)

        ml.merge_adapter(model, adapter_name="default")

        after = dict(model.named_parameters())[target + ".weight"]
        self.assertTrue(torch.allclose(after, before[target + ".weight"] + expected_delta, atol=1e-4),
                        "fused weight must equal base + scaling * B@A")
        # untouched modules must not move
        for name in ("blocks.0.self_attn.k", "blocks.1.cross_attn.v"):
            self.assertTrue(torch.equal(dict(model.named_parameters())[name + ".weight"],
                                       before[name + ".weight"]))
        del model

    def test_after_unload_no_lora_keys_and_no_peft_config(self):
        model = tiny_model()
        tsl.inject_lora(model, rank=8, alpha=16)
        ml.merge_adapter(model, adapter_name="default")
        names = [n for n, _ in model.named_parameters()]
        self.assertTrue(names)
        self.assertFalse([n for n in names if "lora_" in n])
        self.assertFalse(hasattr(model, "peft_config") and model.peft_config)
        del model


class TestAdapterRoundTrip(unittest.TestCase):
    def test_saved_adapter_reproduces_merged_weights(self):
        torch.manual_seed(1)
        donor = tiny_model()
        donor_before = {n: p.detach().clone() for n, p in donor.named_parameters()}
        tsl.inject_lora(donor, rank=8, alpha=16)
        from peft import get_peft_model_state_dict
        adapter_sd = get_peft_model_state_dict(donor, adapter_name="default")
        ml.merge_adapter(donor, adapter_name="default")
        donor_after = {n: p.detach().clone() for n, p in donor.named_parameters()}
        delta = {n: donor_after[n] - donor_before[n] for n in donor_after}

        fresh = tiny_model()
        fresh_before = {n: p.detach().clone() for n, p in fresh.named_parameters()}
        tsl.inject_lora(fresh, rank=8, alpha=16)
        ml.merge_adapter(fresh, adapter_sd=adapter_sd, adapter_name="default")
        for n, p in fresh.named_parameters():
            self.assertTrue(torch.allclose(p, fresh_before[n] + delta[n], atol=1e-6),
                            f"{n} got a different merge delta")
        # only LoRA-target weights may move
        moved = [n for n in delta if delta[n].abs().max().item() > 0]
        self.assertTrue(all(any(n.endswith("." + t) for t in tsl.LORA_TARGETS) for n in moved),
                        f"non-target weights moved: {[n for n in moved][:3]}")
        self.assertEqual({n for n, _ in fresh.named_parameters()},
                         {n for n, _ in donor.named_parameters()})
        del donor, fresh

    def test_unknown_adapter_keys_are_rejected(self):
        model = tiny_model()
        tsl.inject_lora(model, rank=8, alpha=16)
        bad = {"nope.lora_A.default.weight": torch.zeros(8, 64)}
        with self.assertRaises(Exception):
            ml.merge_adapter(model, adapter_sd=bad, adapter_name="default")
        del model


if __name__ == "__main__":
    unittest.main(verbosity=2)
