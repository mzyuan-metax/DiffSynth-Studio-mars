"""torch.compile (inductor) + flex_attention 真卡验证（Mars GPU）"""
import time
import torch
import torch.nn.functional as F

print("torch:", torch.__version__)

# 1. inductor 后端探测
try:
    import torch._inductor.config as ind_cfg
    print("[inductor] import OK; default device backend:", getattr(ind_cfg, "device", None))
except Exception as e:
    print("[inductor] import FAIL:", type(e).__name__, e)

# 2. 基础 torch.compile（inductor 代码生成）
try:
    lin = torch.nn.Linear(512, 512, bias=False).to("cuda", torch.bfloat16).eval()
    x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y_eager = lin(x)
    t0 = time.time()
    lin_c = torch.compile(lin, dynamic=False)
    y_comp = lin_c(x)  # 触发编译
    torch.cuda.synchronize()
    t_compile = time.time() - t0
    d = (y_comp.float() - y_eager.float()).abs().max().item()
    print(f"[compile] first-call(含编译): {t_compile:.1f}s, maxdiff vs eager: {d:.4e}")
    with torch.no_grad():
        t0 = time.time()
        for _ in range(20): lin_c(x)
        torch.cuda.synchronize()
        t_c = (time.time() - t0) / 20 * 1000
        t0 = time.time()
        for _ in range(20): lin(x)
        torch.cuda.synchronize()
        t_e = (time.time() - t0) / 20 * 1000
    print(f"[compile] compiled fwd: {t_c:.2f}ms vs eager: {t_e:.2f}ms, speedup={t_e/t_c:.2f}x")
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"[compile] FAIL: {type(e).__name__}: {str(e)[:300]}")

# 3. flex_attention（causal + 非 causal）
try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    q = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
    fa_c = torch.compile(flex_attention, dynamic=False)

    t0 = time.time()
    bm = create_block_mask(lambda b, h, qi, ki: qi >= ki, 2, 8, 512, 512, device="cuda")
    out_c = fa_c(q, k, v, block_mask=bm)
    torch.cuda.synchronize()
    ref_c = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    dc = (out_c.float() - ref_c.float()).abs().max().item()
    print(f"[flex causal] first-call(含编译): {time.time()-t0:.1f}s, maxdiff vs SDPA: {dc:.4e}, finite={torch.isfinite(out_c).all().item()}")

    t0 = time.time()
    out_f = fa_c(q, k, v)
    torch.cuda.synchronize()
    ref_f = F.scaled_dot_product_attention(q, k, v)
    df = (out_f.float() - ref_f.float()).abs().max().item()
    print(f"[flex full]   first-call: {time.time()-t0:.1f}s, maxdiff vs SDPA: {df:.4e}, finite={torch.isfinite(out_f).all().item()}")

    with torch.no_grad():
        t0 = time.time()
        for _ in range(10): fa_c(q, k, v, block_mask=bm)
        torch.cuda.synchronize()
        t_fc = (time.time() - t0) / 10 * 1000
        t0 = time.time()
        for _ in range(10): F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        t_sd = (time.time() - t0) / 10 * 1000
    print(f"[flex causal] fwd: {t_fc:.2f}ms vs SDPA: {t_sd:.2f}ms, ratio={t_fc/t_sd:.2f}x")
    print("INDUCTOR_FLEX_OK")
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"[flex] FAIL: {type(e).__name__}: {str(e)[:300]}")
