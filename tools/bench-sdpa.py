# SDPA 后端对比微基准：模拟 Matrix-Game 2.0 稳态 block 的注意力形状
# q: 当前 block 3 latent frames × 3520 tokens；kv: 累积 cache（21 帧 × 3520）
import torch, time
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.manual_seed(0)
dev = 'cuda'
heads, d = 24, 128
for kv_frames in (6, 12, 21):
    q = torch.randn(1, heads, 3 * 3520, d, device=dev, dtype=torch.bfloat16)
    kv = torch.randn(1, heads, kv_frames * 3520, d, device=dev, dtype=torch.bfloat16)
    print(f"--- kv={kv_frames} frames ({kv_frames*3520} tokens) ---")
    for name, backends in [
        ('math', [SDPBackend.MATH]),
        ('mem_efficient', [SDPBackend.EFFICIENT_ATTENTION]),
        ('flash', [SDPBackend.FLASH_ATTENTION]),
        ('default(all)', [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]),
    ]:
        try:
            with sdpa_kernel(backends):
                # warmup
                o = torch.nn.functional.scaled_dot_product_attention(q, kv, kv)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(3):
                    o = torch.nn.functional.scaled_dot_product_attention(q, kv, kv)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / 3
            print(f"  {name:18s} {dt*1000:8.1f} ms  peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
        except Exception as e:
            print(f"  {name:18s} FAIL: {type(e).__name__}: {str(e)[:80]}")
        torch.cuda.reset_peak_memory_stats()
    del q, kv
    torch.cuda.empty_cache()
