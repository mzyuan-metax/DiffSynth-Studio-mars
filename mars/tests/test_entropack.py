"""entropack eager 后端 + diffsynth entropack 量化路径验证（Mars GPU，无 cupy GPU 编解码）"""
import time
import torch
import torch.nn as nn

# 1. entropack 后端选择（预期：无 cupy → eager 回退）
import entropack as ep
from entropack import backends as ep_backends
print("BACKENDS:", [(b.name, b.priority) for b in ep_backends.BACKENDS])
for b in sorted(ep_backends.BACKENDS, key=lambda x: -x.priority):
    if b.probe is None:
        print(f"  {b.name}: no probe (fallback)"); continue
    try:
        r = b.probe()
        print(f"  {b.name}: probe -> {r}")
    except Exception as e:
        print(f"  {b.name}: probe failed -> {type(e).__name__}: {e}")

# 2. diffsynth 量化路径：entropack_lossy_quant_int8_raw（2.2.x 默认 lowvram 方法）
from diffsynth.core.quant.config import QuantizeConfig, describe_quant_method
describe_quant_method("entropack_lossy_quant_int8_raw")

torch.manual_seed(0)
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 1024, bias=False)
        self.fc2 = nn.Linear(1024, 512, bias=False)
    def forward(self, x):
        return self.fc2(torch.nn.functional.silu(self.fc1(x)))

m = Toy().to("cuda", torch.bfloat16).eval()
x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
with torch.no_grad():
    y_fp = m(x)
    # fp 基线 forward 计时
    for _ in range(3): m(x)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(10): m(x)
    torch.cuda.synchronize()
    t_fp = (time.time() - t0) / 10
print(f"fp baseline forward: {t_fp*1000:.2f}ms")

cfg = QuantizeConfig(method="entropack_lossy_quant_int8_raw")
t0 = time.time()
cfg.quantize_model(m, compute_device="cuda")
t_quant = time.time() - t0
print(f"quantize_model: {t_quant:.2f}s")

with torch.no_grad():
    t0 = time.time()
    y_q = m(x)
    torch.cuda.synchronize()
    t_fwd1 = time.time() - t0
    for _ in range(3): m(x)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(10): m(x)
    torch.cuda.synchronize()
    t_q = (time.time() - t0) / 10

err = (y_q.float() - y_fp.float()).abs()
rel = (err.max() / y_fp.float().abs().max()).item()
print(f"quantized forward#1: {t_fwd1*1000:.1f}ms, forward(avg10): {t_q*1000:.2f}ms, slowdown={t_q/t_fp:.1f}x")
print(f"quant error: max_abs={err.max().item():.4e}, rel={rel:.4e}, finite={torch.isfinite(y_q).all().item()}")
print(f"mem: {torch.cuda.memory_allocated()/1024**2:.1f} MB")
print("ENTROPACK_TEST_DONE")