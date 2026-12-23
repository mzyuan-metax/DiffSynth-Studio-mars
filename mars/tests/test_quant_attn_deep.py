"""sageattention / spargeattention 深度对拍（Mars GPU 真卡）

维度：D=64 (SD1.5) / D=128 (Wan2.1 DiT)；S=512 / 4096 / 14040 (Wan 实际 token 数)。
数值精度 vs torch SDPA + 延迟/吞吐。
"""
import time
import torch
import torch.nn.functional as F
import sageattention
import spargeattention

def bench(fn, warm=2, n=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.time() - t0) / n * 1000

def run_case(S, H, D, dtype=torch.bfloat16):
    torch.manual_seed(0)
    # BHSD for SDPA/sageattn(HND)
    q = torch.randn(1, H, S, D, device="cuda", dtype=dtype)
    k = torch.randn(1, H, S, D, device="cuda", dtype=dtype)
    v = torch.randn(1, H, S, D, device="cuda", dtype=dtype)
    # NHD [B,S,H,D] contiguous for spargeattn
    qn = q.transpose(1, 2).contiguous()
    kn = k.transpose(1, 2).contiguous()
    vn = v.transpose(1, 2).contiguous()
    fl = 4 * S * S * H * D
    ref = F.scaled_dot_product_attention(q, k, v)
    t_sd = bench(lambda: F.scaled_dot_product_attention(q, k, v))
    print(f"== S={S} H={H} D={D} {str(dtype).split('.')[-1]} ==", flush=True)
    print(f"  [sdpa] {t_sd:.1f} ms = {fl/(t_sd/1000)/1e12:.1f} TFLOPS (ref)", flush=True)
    cases = [
        ("sageattn", lambda: sageattention.sageattn(q, k, v, tensor_layout="HND"), False),
        ("spargeattn", lambda: spargeattention.spargeattn(qn, kn, vn, tensor_layout="NHD"), True),
    ]
    for name, fn, nhd in cases:
        try:
            out = fn()
            t = bench(fn)
            o = out.transpose(1, 2) if nhd else out
            if o.shape != ref.shape:
                print(f"  [{name}] shape mismatch: {tuple(o.shape)} vs {tuple(ref.shape)}", flush=True)
                continue
            diff = (o.float() - ref.float()).abs().max().item()
            rel = (o.float() - ref.float()).abs().mean().item() / (ref.float().abs().mean().item() + 1e-8)
            print(f"  [{name}] {t:.1f} ms = {fl/(t/1000)/1e12:.1f} TFLOPS | maxdiff={diff:.4e} rel={rel:.4e} | dtype={o.dtype} finite={torch.isfinite(o).all().item()} | speedup={t_sd/t:.2f}x", flush=True)
        except Exception as e:
            print(f"  [{name}] FAIL: {type(e).__name__}: {str(e)[:220]}", flush=True)

for S, H, D in [(512, 8, 64), (512, 12, 128), (4096, 12, 128), (14040, 12, 128)]:
    try:
        run_case(S, H, D)
    except Exception as e:
        print(f"== S={S} H={H} D={D} OUTER FAIL: {type(e).__name__}: {str(e)[:200]}", flush=True)
print("QUANT_ATTN_DEEP_OK")