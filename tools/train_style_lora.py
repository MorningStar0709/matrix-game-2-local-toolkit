"""LoRA fine-tuning smoke for Matrix-Game 2.0 (CausalWanModel) on one RTX 5090 Laptop 24GB.

Goal: prove that 24GB can fine-tune the 1.3B action-conditioned causal video DiT with
LoRA — acceptance = loss decreases over N steps + record peak VRAM.

Design (all choices verified against upstream code, see README "LoRA 微调冒烟"):
- Base weights: models/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors
  (the same distilled checkpoint the interactive entry uses; keys carry the "model."
  prefix so WanDiffusionWrapper.load_state_dict accepts them directly).
- Training forward: CausalWanModel.forward dispatches kv_cache=None to _forward_train
  (wan/modules/causal_model.py:851-859). num_frame_per_block is pinned to 3 to match
  the streaming/inference semantics before the first forward (masks are cached).
- Flow matching: FlowMatchScheduler(shift=5.0).add_noise gives
  x_t = (1-sigma) * x0 + sigma * noise, so the regression target is v = noise - x0.
- Conditioning mirrors inference_streaming.py:105-133: resizecrop 352x640 -> VAE tiled
  encode (61 real frames = 4*(F-1)+1) -> cond_concat = [mask[:, :4], latent]; CLIP
  visual_context via vae.clip.encode_video; action conds of length 1+4*(F-1).
- LoRA via diffusers PeftAdapterMixin.add_adapter on attention q/k/v/o only.

No upstream file is modified; this script only imports from upstream/Matrix-Game-2.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image
from safetensors.torch import load_file, save_file
from torchvision.transforms import v2

WORLDLAB = Path(__file__).resolve().parent.parent
UPSTREAM = Path(os.environ.get("WORLDLAB_UPSTREAM", WORLDLAB / "upstream")) / "Matrix-Game-2"
MODELS = WORLDLAB / "models" / "Matrix-Game-2.0"
DISTILLED_CKPT = MODELS / "base_distilled_model" / "base_distill.safetensors"
CONFIG_PATH = UPSTREAM / "configs" / "distilled_model" / "universal"

PIXEL_H, PIXEL_W = 352, 640
LATENT_H, LATENT_W = 44, 80
Z_DIM = 16

LORA_TARGETS = [
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
]

KEYBOARD_TOKENS = {"w": [1, 0, 0, 0], "s": [0, 1, 0, 0], "a": [0, 0, 1, 0], "d": [0, 0, 0, 1], "q": [0, 0, 0, 0]}
CAMERA_TOKENS = {"i": [0.1, 0.0], "k": [-0.1, 0.0], "j": [0.0, -0.1], "l": [0.0, 0.1], "u": [0.0, 0.0]}

def action_cond_length(num_latent_frames: int) -> int:
    """Action cond length used by cond_current/combine_data: 1 + 4*(F-1)."""
    return 1 + 4 * (num_latent_frames - 1)


def build_action_cond(keyboard: str = "q", camera: str = "u", num_latent_frames: int = 15,
                      device="cpu", dtype=torch.float32) -> dict:
    """Build keyboard/mouse action conditioning of length 1+4*(F-1)."""
    k = KEYBOARD_TOKENS[keyboard.lower()]
    m = CAMERA_TOKENS[camera.lower()]
    n = action_cond_length(num_latent_frames)
    keyboard_cond = torch.tensor(k, dtype=dtype).view(1, 1, 4).repeat(1, n, 1).to(device)
    mouse_cond = torch.tensor(m, dtype=dtype).view(1, 1, 2).repeat(1, n, 1).to(device)
    return {"keyboard_cond": keyboard_cond, "mouse_cond": mouse_cond}


def resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    """Center crop to aspect then let frame_process resize (copy of inference_streaming._resizecrop)."""
    w, h = image.size
    if h / w > th / tw:
        new_w = int(w)
        new_h = int(new_w * th / tw)
    else:
        new_h = int(h)
        new_w = int(new_h * tw / th)
    left = (w - new_w) / 2
    top = (h - new_h) / 2
    return image.crop((left, top, left + new_w, top + new_h))


def make_frame_process():
    return v2.Compose([
        v2.Resize(size=(PIXEL_H, PIXEL_W), antialias=True),
        v2.ToTensor(),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def image_to_first_frame(path: str, frame_process=None) -> torch.Tensor:
    """Load image -> [1, 3, 1, PIXEL_H, PIXEL_W] float32 in [-1, 1]."""
    frame_process = frame_process or make_frame_process()
    image = Image.open(path).convert("RGB")
    image = resizecrop(image, PIXEL_H, PIXEL_W)
    return frame_process(image)[None, :, None, :, :]


def _import_upstream():
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


def load_vae(device, dtype=torch.float16):
    """Wan VAE (encoder+decoder) wrapper with .clip, exactly as inference_streaming does."""
    _import_upstream()
    from wan.vae.wanx_vae import get_wanx_vae_wrapper
    vae = get_wanx_vae_wrapper(str(MODELS), dtype)
    vae.requires_grad_(False)
    vae.eval()
    return vae.to(device, dtype)


def load_generator(device, ckpt: Path = DISTILLED_CKPT, grad_ckpt: bool = True):
    """WanDiffusionWrapper with the distilled interactive checkpoint loaded."""
    _import_upstream()
    from utils.wan_wrapper import WanDiffusionWrapper
    # inference_universal.yaml model_kwargs: timestep_shift 5.0 + this config dir (defaults match)
    generator = WanDiffusionWrapper(model_config=str(CONFIG_PATH), timestep_shift=5.0, is_causal=True)
    state_dict = load_file(str(ckpt))
    generator.load_state_dict(state_dict)
    generator.to(device=device, dtype=torch.bfloat16)
    # scheduler sigma/timestep tables: pin to device (add_noise pins them on
    # first call, but a cuda timestep against a still-cpu table would crash)
    generator.scheduler.sigmas = generator.scheduler.sigmas.to(device)
    generator.scheduler.timesteps = generator.scheduler.timesteps.to(device)
    # match streaming semantics (masks/action rope are cached on first forward)
    generator.model.num_frame_per_block = 3
    if grad_ckpt:
        # diffusers' enable_gradient_checkpointing() passes kwargs upstream's
        # _set_gradient_checkpointing(module, value) does not accept; the forward path
        # gates on the plain attribute (causal_model.py:700,835) -> set it directly
        generator.model.gradient_checkpointing = True
    return generator


def encode_sample(vae, first_frame: torch.Tensor, num_latent_frames: int, device):
    """VAE-encode a static clip (image repeated 4*(F-1)+1 times) -> latent/cond_concat/visual_context."""
    real_frames = 4 * (num_latent_frames - 1) + 1
    clip = first_frame.to(device=device, dtype=torch.float16)
    clip = torch.cat([clip, torch.zeros_like(clip).repeat(1, 1, real_frames - 1, 1, 1)], dim=2)
    tiler_kwargs = {"tiled": True, "tile_size": [44, 80], "tile_stride": [23, 38]}
    # vae.encode returns CPU latents (inference_streaming.py:111 does .to(device) after encode)
    latent = vae.encode(clip, device=device, **tiler_kwargs).to(device=device).float()  # [1, 16, F, 44, 80]
    mask_cond = torch.ones_like(latent)
    mask_cond[:, :, 1:] = 0
    cond_concat = torch.cat([mask_cond[:, :4], latent], dim=1)
    visual_context = vae.clip.encode_video(first_frame.to(device=device, dtype=torch.float16)).to(device=device)
    return {"latent": latent, "cond_concat": cond_concat.to(torch.bfloat16),
            "visual_context": visual_context.to(torch.bfloat16)}


def inject_lora(model, rank: int = 8, alpha: int = 16):
    from peft import LoraConfig
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                        target_modules=LORA_TARGETS)
    model.add_adapter(config, adapter_name="default")
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    return len(trainable), sum(p.numel() for p in trainable), frozen


def compile_flex_attention():
    """Compile the uncompiled flex_attention in causal_model.

    Upstream left `flex_attention = torch.compile(flex_attention, dynamic=False,
    mode="max-autotune-no-cudagraphs")` commented out (causal_model.py:22-26,
    "weird channel/head configurations require max-autotune"); uncompiled it
    falls back to math_attention, which materializes the full score matrix
    (13,200 tokens -> ~8 GiB) and OOMs the backward pass. Rebinding the module
    global is enough: _forward_train looks the name up at call time.
    """
    from torch.nn.attention.flex_attention import flex_attention
    import wan.modules.causal_model as cm
    compiled = torch.compile(flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")
    cm.flex_attention = compiled
    return compiled


def flow_target_and_noisy(generator, x0: torch.Tensor, timestep: torch.Tensor):
    """Sample noise, corrupt with the flow scheduler, return (noisy_bf16, target).

    timestep must live on the same device as the latent: the scheduler pins its
    sigma table to noise.device on first add_noise (scheduler.py:170-171), and
    load_generator has already moved both tables to the training device.
    """
    b, c, f, h, w = x0.shape
    x0f = rearrange(x0, "b c f h w -> (b f) c h w")
    noisef = torch.randn_like(x0f)
    noisyf = generator.scheduler.add_noise(x0f, noisef, timestep.flatten(0, 1))
    noisy = rearrange(noisyf, "(b f) c h w -> b c f h w", b=b)
    target = rearrange(noisef - x0f, "(b f) c h w -> b c f h w", b=b)
    return noisy.to(torch.bfloat16), target


def train_step(generator, sample: dict, action_cond: dict, timestep: torch.Tensor):
    noisy, target = flow_target_and_noisy(generator, sample["latent"], timestep)
    cond = {"cond_concat": sample["cond_concat"], "visual_context": sample["visual_context"],
            "keyboard_cond": action_cond["keyboard_cond"].to(torch.bfloat16),
            "mouse_cond": action_cond["mouse_cond"].to(torch.bfloat16)}
    # keep [B, F]: the wrapper only flattens t when uniform_timestep is set
    # (wan_wrapper.py:154-157), and _forward_train uses t.shape for e0
    flow_pred, _ = generator(noisy, cond, timestep=timestep)
    loss = F.mse_loss(flow_pred.float(), target.float())
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True,
                    help="training images (one or more local paths)")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--frames", type=int, default=15, help="latent frames (real = 4*(F-1)+1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(WORLDLAB / "outputs" / "lora-smoke"))
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--no-flex-compile", action="store_true",
                    help="skip torch.compile of flex_attention (OOMs in math fallback)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = args.images
    missing = [p for p in images if not Path(p).is_file()]
    if missing:
        ap.error(f"training images do not exist: {missing}")
    print(f"[data] {len(images)} images: {[Path(p).name for p in images]}", flush=True)

    print("[load] VAE ...", flush=True)
    vae = load_vae(device)
    print("[load] generator + distilled ckpt ...", flush=True)
    generator = load_generator(device, grad_ckpt=not args.no_grad_ckpt)
    n_train, n_params, frozen_ok = inject_lora(generator.model, args.rank, args.alpha)
    print(f"[lora] targets={LORA_TARGETS} trainable_tensors={n_train} params={n_params/1e6:.2f}M base_frozen={frozen_ok}", flush=True)
    assert frozen_ok and n_params > 0, "LoRA injection failed"

    print("[data] encoding latents (tiled VAE) ...", flush=True)
    frame_process = make_frame_process()
    samples = []
    for p in images:
        ff = image_to_first_frame(p, frame_process)
        s = encode_sample(vae, ff, args.frames, device)
        s["name"] = Path(p).stem
        samples.append(s)
        print(f"[data] {Path(p).name} latent={tuple(s['latent'].shape)}", flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    params = [p for p in generator.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    if not args.no_flex_compile:
        print("[compile] flex_attention (upstream left it uncompiled; math fallback OOMs)", flush=True)
        compile_flex_attention()
        print("[compile] done", flush=True)

    torch.cuda.reset_peak_memory_stats()
    log = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        sample = samples[(step - 1) % len(samples)]
        t = torch.randint(1, 1000, (1, args.frames), device=device, dtype=torch.long)
        loss = train_step(generator, sample, build_action_cond(device=device), t)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        vram = torch.cuda.max_memory_allocated() / 2**30
        log.append({"step": step, "loss": loss.item(), "grad_norm": gn, "vram_giB": vram})
        print(f"[step {step:03d}] loss={loss.item():.6f} grad_norm={gn:.3f} "
              f"peak_vram={vram:.2f}GiB elapsed={time.time()-t0:.1f}s img={sample['name']}", flush=True)

    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"[done] steps={args.steps} first_loss={log[0]['loss']:.6f} last_loss={log[-1]['loss']:.6f} "
          f"peak_vram={peak:.2f}GiB wall={time.time()-t0:.1f}s", flush=True)

    from peft import get_peft_model_state_dict
    sd = get_peft_model_state_dict(generator.model, adapter_name="default")
    save_file(sd, str(out / "adapter_model.safetensors"))
    generator.model.peft_config["default"].save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps(
        {"args": vars(args), "peak_vram_giB": peak, "log": log,
         "first_loss": log[0]["loss"], "last_loss": log[-1]["loss"]}, indent=2))
    print(f"[save] {out/'adapter_model.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
