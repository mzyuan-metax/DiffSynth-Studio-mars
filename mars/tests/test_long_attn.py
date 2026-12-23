"""S=14040 长序列 dense 注意力后端对拍：SDPA / FA2 / FA3 / flashinfer single_prefill"""
import time
import torch
import torch.nn.functional as F
import flash_attn
import flash_attn_3.flash_attn_interface as fa3
from flashinfer.prefill import single_prefill_with_kv_cache as fi_prefill

torch.manual_seed(0)
S, H, D = 14040, 12, 128
Q = torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16)  # NHD layout for flashinfer
K = torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16)
V = torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16)
q = Q.permute(1, 0, 2).unsqueeze(0).contiguous()   # BHSD for sdpa / diffsynth fa2/fa3
k = K.permute(1, 0, 2).unsqueeze(0).contiguous()
v = V.permute(1, 0, 2).unsqueeze(0).contiguous()

def bench(fn, n=5, warm=2):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.time() - t0) / n * 1000

fl = 4 * S * S * H * D
backends = {
    "sdpa": lambda: F.scaled_dot_product_attention(q, k, v),
    "fa2": lambda: flash_attn.flash_attn_func(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2))[0].unsqueeze(0).transpose(1,2),
    "fa3": lambda: fa3.flash_attn_func(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2))[0].unsqueeze(0).transpose(1,2),
    "flashinfer": lambda: fi_prefill(Q, K, V, backend="auto").unsqueeze(0).permute(0, 2, 1, 3),
}
ref = None
for name, fn in backends.items():
    try:
        out = fn()  # 先真实产出一个输出张量（同步由下方 result 触发）
        t = bench(fn)
        if ref is None:
            ref = out.float().clone()
        diff = (out.float() - ref).abs().max().item()
        print(f"[{name}] {t:.1f} ms = {fl/(t/1000)/1e12:.1f} TFLOPS | maxdiff vs sdpa={diff:.4e} | finite={torch.isfinite(out).all().item()}", flush=True)
    except Exception as e:
        print(f"[{name}] FAIL: {type(e).__name__}: {str(e)[:200] + " ... " + str(e)[-600:]}", flush=True)
print("LONG_ATTN_OK")