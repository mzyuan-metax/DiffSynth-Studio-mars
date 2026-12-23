"""hcTriton kernel 冒烟：vidu_s3 RoPE + magi2 sigmoid_affine（Mars GPU）"""
import time
import torch

dev = torch.device("cuda")

# --- vidu_s3_kernels: video_rotary (build_phases kernel) + apply_rotary (rotate kernel) ---
from diffsynth.models.vidu_s3_kernels import video_rotary, apply_rotary
t0 = time.time()
phases = video_rotary(grids=[(2, 4, 4)], start=0, head_dim=64, device=dev, mode="exp2")
torch.cuda.synchronize()
print(f"[vidu] build_phases: {(time.time()-t0)*1000:.1f}ms, cos={tuple(phases.cos.shape)} widths={phases.widths}")
x = torch.randn(32, 8, 64, device=dev, dtype=torch.bfloat16)
t0 = time.time()
y = apply_rotary(x, phases)
torch.cuda.synchronize()
print(f"[vidu] apply_rotary: {(time.time()-t0)*1000:.1f}ms, out={tuple(y.shape)} finite={torch.isfinite(y).all().item()}")
# 参考：fp32 手工 RoPE 抽查（split-half 语义：段内 (j, w/2+j) 通道对旋转）
cos, sin, widths = phases
T = x.shape[0]
x32 = x.float()
ref = x32.clone()
off = 0    # 通道偏移
col = 0    # cos/sin 表列偏移（按 half 累加）
for w in widths:
    half = w // 2
    c = cos[:T, col:col+half].unsqueeze(1)   # [T,1,half]
    s = sin[:T, col:col+half].unsqueeze(1)
    a = x32[:, :, off:off+half]
    b = x32[:, :, off+half:off+w]
    ref[:, :, off:off+half] = a*c - b*s
    ref[:, :, off+half:off+w] = a*s + b*c
    off += w
    col += half
d = (y.float() - ref).abs().max().item()
print(f"[vidu] rope ref-check maxdiff={d:.4e} {'PASS' if d < 0.05 else 'CHECK'}")

# --- magi2_kernels: sigmoid_affine (wrap_triton 路径) ---
from diffsynth.models.magi2_kernels import _triton_sigmoid_affine_forward
t0 = time.time()
xx = torch.randn(64, 256, device=dev, dtype=torch.bfloat16)
alpha = torch.tensor(1.0, device=dev, dtype=torch.bfloat16)
bias = torch.randn(256, device=dev, dtype=torch.bfloat16)
out = _triton_sigmoid_affine_forward(xx, alpha, bias, 1.0, 1.0, torch.bfloat16)
torch.cuda.synchronize()
print(f"[magi2] sigmoid_affine: {(time.time()-t0)*1000:.1f}ms, out={tuple(out.shape)} finite={torch.isfinite(out).all().item()}")
ref2 = torch.sigmoid(alpha.float() * xx.float() + bias.float()).to(torch.bfloat16)
d2 = (out.float() - ref2.float()).abs().max().item()
print(f"[magi2] ref-check maxdiff={d2:.4e} {'PASS' if d2 < 0.02 else 'CHECK'}")
print("TRITON_SMOKE_OK")