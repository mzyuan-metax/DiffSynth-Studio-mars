"""torchao 量化路径在 Mars 上的可用性验证（diffsynth torchao_int4_w4a16 / int8_w8a16）"""
import time
import torch
import torch.nn as nn

import torchao
print("torchao:", torchao.__version__)

from diffsynth.core.quant.config import QuantizeConfig, describe_quant_method

torch.manual_seed(0)
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 1024, bias=False)
        self.fc2 = nn.Linear(1024, 512, bias=False)
    def forward(self, x):
        return self.fc2(torch.nn.functional.silu(self.fc1(x)))

x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)

for method in ["torchao_int4_w4a16", "torchao_int8_w8a16", "torchao_int8_w8a8"]:
    print(f"\n===== {method} =====")
    try:
        describe_quant_method(method)
    except Exception as e:
        print("describe err:", e); continue
    m = Toy().to("cuda", torch.bfloat16).eval()
    with torch.no_grad():
        y_fp = m(x)
    try:
        cfg = QuantizeConfig(method=method)
        t0 = time.time()
        cfg.quantize_model(m, compute_device="cuda")
        t_q = time.time() - t0
        with torch.no_grad():
            t0 = time.time()
            y_q = m(x)
            torch.cuda.synchronize()
            t_f1 = time.time() - t0
            for _ in range(3): m(x)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10): m(x)
            torch.cuda.synchronize()
            t_f = (time.time() - t0) / 10
        err = (y_q.float() - y_fp.float()).abs()
        print(f"quantize: {t_q:.2f}s | fwd#1: {t_f1*1000:.1f}ms | fwd(avg10): {t_f*1000:.2f}ms")
        print(f"err: max_abs={err.max().item():.4e} rel={(err.max()/y_fp.float().abs().max()).item():.4e} finite={torch.isfinite(y_q).all().item()}")
        print(f"RESULT: {method} OK")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"RESULT: {method} FAIL: {type(e).__name__}: {e}")
print("TORCHAO_TEST_DONE")