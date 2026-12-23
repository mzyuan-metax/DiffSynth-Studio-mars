"""Mars GPU roofline 微基准：bf16 matmul / SDPA(Wan 形状) / conv —— 峰值对照 240 TFLOPS"""
import time
import torch
import torch.nn.functional as F

def bench(fn, n=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n

# 1. bf16 matmul TFLOPS（compute-bound roofline）
for n in (4096, 8192):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    dt = bench(lambda: a @ b)
    print(f"[matmul] {n}x{n} bf16: {dt*1000:.2f} ms = {2*n**3/dt/1e12:.1f} TFLOPS (peak 240)")

# 2. SDPA @ Wan2.1-1.3B 实际形状（S=14040 tokens, H=12, D=128）——注意力 roofline
S, H, D = 14040, 12, 128
q = torch.randn(1, H, S, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, H, S, D, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, H, S, D, device="cuda", dtype=torch.bfloat16)
dt = bench(lambda: F.scaled_dot_product_attention(q, k, v), n=5)
# 单层 attn FLOPs = 4 * S^2 * H * D (QK^T + PV, 2 matmul x 2)
fl = 4 * S * S * H * D
print(f"[sdpa] Wan shape (1,{H},{S},{D}) bf16: {dt*1000:.1f} ms = {fl/dt/1e12:.1f} TFLOPS (peak 240)")
print(f"[sdpa] per-layer attn cost x30 layers x2 CFG = {fl*30*2/dt/1e12*0+dt*60:.2f} s/step attention-only lower bound")

# 3. conv bench（SD1.5 UNet 主力算子）：典型 512x512 conv 形状
x = torch.randn(2, 320, 64, 64, device="cuda", dtype=torch.bfloat16)  # CFG batch2
w = torch.randn(320, 320, 3, 3, device="cuda", dtype=torch.bfloat16)
dt = bench(lambda: F.conv2d(x, w, padding=1))
fl_conv = 2 * x.numel() * w.shape[0] * 9  # 2*MACs, MACs = N*H*W*Cout*9
print(f"[conv] 2x320x64x64 k3 s1: {dt*1000:.2f} ms = {fl_conv/dt/1e12:.1f} TFLOPS")

# 4. 内存带宽（read）对照 1465 GB/s 实测基线
big = torch.empty(2 * 1024**3 // 2, device="cuda", dtype=torch.bfloat16)  # 2GB
big.normal_()
dt = bench(lambda: big.sum(), n=5)
print(f"[bw] 2GB bf16 reduce: {dt*1000:.2f} ms = {2/dt:.0f} GB/s (基线 1465)")
print("MICRO_OK")