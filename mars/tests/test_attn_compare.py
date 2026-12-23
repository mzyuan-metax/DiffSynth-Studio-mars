"""FA2-mars vs torch SDPA 数值对拍 + 性能对比（Mars GPU）"""
import time
import torch
from diffsynth.core.attention.flash_attention import flash_attention_2, FLASH_ATTN_2_AVAILABLE
from diffsynth.core.attention.torch_attention import torch_sdpa

assert FLASH_ATTN_2_AVAILABLE, "flash_attn 2 (mars) not available"

torch.manual_seed(0)
results = []
for (B, H, S, D) in [(2, 8, 512, 64), (1, 12, 2048, 128), (2, 40, 1024, 128)]:
    for dtype in (torch.bfloat16, torch.float16):
        q = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
        k = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
        v = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
        o_fa = flash_attention_2(q, k, v, "b n s d", "b n s d", "b n s d")
        o_sd = torch_sdpa(q, k, v, "b n s d", "b n s d", "b n s d")
        # causal 对拍
        o_fa_c = flash_attention_2(q, k, v, "b n s d", "b n s d", "b n s d", is_causal=True)
        o_sd_c = torch_sdpa(q, k, v, "b n s d", "b n s d", "b n s d", is_causal=True)
        d1 = (o_fa.float() - o_sd.float()).abs().max().item()
        d2 = (o_fa_c.float() - o_sd_c.float()).abs().max().item()
        # 计时
        def bench(fn, n=20):
            for _ in range(3): fn()
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(n): fn()
            torch.cuda.synchronize(); return (time.time() - t0) / n * 1000
        t_fa = bench(lambda: flash_attention_2(q, k, v, "b n s d", "b n s d", "b n s d"))
        t_sd = bench(lambda: torch_sdpa(q, k, v, "b n s d", "b n s d", "b n s d"))
        ok = d1 < 0.05 and d2 < 0.05
        results.append((B, H, S, D, str(dtype).split(".")[-1], d1, d2, t_fa, t_sd))
        print(f"B{B} H{H} S{S} D{D} {dtype}: maxdiff={d1:.4e} causal_maxdiff={d2:.4e} "
              f"FA2={t_fa:.2f}ms SDPA={t_sd:.2f}ms speedup={t_sd/t_fa:.2f}x {'PASS' if ok else 'CHECK'}", flush=True)

fails = [r for r in results if not (r[5] < 0.05 and r[6] < 0.05)]
print(f"TOTAL={len(results)} FAIL={len(fails)}")
print("ATTN_COMPARE_OK" if not fails else "ATTN_COMPARE_CHECK")