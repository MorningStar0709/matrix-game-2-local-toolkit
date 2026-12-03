"""Bake a trained LoRA adapter into plain Matrix-Game 2.0 DiT weights.

Produces a checkpoint in the same key layout as
models/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors so the
inference/interactive entrypoints can load it with --checkpoint unchanged.

Merge semantics: fused weight = base + scaling * (B @ A) with scaling = alpha/r,
which is exactly what peft applies at inference time -- merging and then running
without the adapter must reproduce the adapter's forward.
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

WORLDLAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORLDLAB / "tools"))
sys.path.insert(0, str(Path(os.environ.get("WORLDLAB_UPSTREAM", WORLDLAB / "upstream")) / "Matrix-Game-2"))

import train_style_lora as tsl  # noqa: E402  (reuses the exact LoRA config + model loader)


def merge_adapter(model, adapter_sd=None, adapter_name="default"):
    """Load `adapter_sd` into an already-adapted `model`, bake it in, unload peft.

    Returns the model with merged weights and no LoRA scaffolding left.
    """
    if adapter_sd is not None:
        from peft import set_peft_model_state_dict
        result = set_peft_model_state_dict(model, adapter_sd, adapter_name=adapter_name)
        unexpected = [k for k in getattr(result, "unexpected_keys", []) if k]
        if unexpected:
            raise ValueError(f"adapter keys not consumed by the model: {unexpected[:5]}")

    model.fuse_lora(adapter_names=[adapter_name])
    model.unload_lora()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(tsl.DISTILLED_CKPT))
    ap.add_argument("--adapter", default=str(WORLDLAB / "outputs" / "lora-smoke"
                                             / "adapter_model.safetensors"))
    ap.add_argument("--out", default=str(tsl.MODELS / "lora_card_style" / "merged.safetensors"))
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    args = ap.parse_args()

    from utils.wan_wrapper import WanDiffusionWrapper

    generator = WanDiffusionWrapper(model_config=tsl.CONFIG_PATH, timestep_shift=5.0, is_causal=True)
    base_sd = load_file(args.checkpoint)
    generator.load_state_dict(base_sd)
    generator.to(torch.bfloat16)
    print(f"[load] base {args.checkpoint}: {len(base_sd)} tensors", flush=True)

    model = generator.model
    tsl.inject_lora(model, rank=args.rank, alpha=args.alpha)
    adapter_sd = load_file(args.adapter)
    n_lora = sum(t.numel() for t in adapter_sd.values())
    print(f"[load] adapter {args.adapter}: {len(adapter_sd)} tensors / {n_lora/1e6:.1f}M params", flush=True)
    merge_adapter(model, adapter_sd=adapter_sd)

    merged_sd = generator.state_dict()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in merged_sd.items()}, str(out))

    missing = set(base_sd) - set(merged_sd)
    extra = set(merged_sd) - set(base_sd)
    print(f"[save] {out}: {len(merged_sd)} tensors "
          f"(missing={len(missing)} extra={len(extra)})", flush=True)
    if missing or extra:
        print(f"[fail] key layout differs: missing={list(missing)[:5]} extra={list(extra)[:5]}", flush=True)
        sys.exit(1)
    if any("lora_" in k for k in merged_sd):
        print("[fail] lora keys survived the merge", flush=True)
        sys.exit(1)
    print("[done] merged checkpoint is drop-in compatible with the base checkpoint", flush=True)


if __name__ == "__main__":
    main()
