"""diffsynth bitsandbytes_nf4/fp4 量化路径 Mars 真卡集成验证"""
import time
import torch
import torch.nn as nn

import bitsandbytes as bnb
print("bitsandbytes-mars:", bnb.__version__)

from diffsynth.core.quant.config import QuantizeConfig

torch.manual_seed(0)

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 1024, bias=False)
        self.fc2 = nn.Linear(1024, 512, bias=False)
    def forward(self, x):
        return self.fc2(torch.nn.functional.silu(self.fc1(x)))

x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)

for method in ["bitsandbytes_nf4", "bitsandbytes_fp4"]:
    print(f"\n===== {method} =====")
    m = Toy().to("cuda", torch.bfloat16).eval()
    with torch.no_grad():
        y_fp = m(x)
        for _ in range(3): m(x)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10): m(x)
        torch.cuda.synchronize()
        t_fp = (time.time() - t0) / 10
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
        rel = (err.max() / y_fp.float().abs().max()).item()
        w0 = m.fc1.weight
        print(f"quantize: {t_q:.2f}s | fwd#1: {t_f1*1000:.1f}ms | fwd(avg10): {t_f*1000:.2f}ms | fp fwd: {t_fp*1000:.2f}ms")
        print(f"packed weight: dtype={w0.dtype} shape={tuple(w0.shape)} (fp was (1024,1024))")
        print(f"err: max_abs={err.max().item():.4e} rel={rel:.4e} finite={torch.isfinite(y_q).all().item()}")
        print(f"RESULT: {method} OK")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"RESULT: {method} FAIL: {type(e).__name__}: {e}")

# state_dict 保存/重载（diffsynth prequantized 流）
print("\n===== save/load roundtrip =====")
m = Toy().to("cuda", torch.bfloat16).eval()
cfg = QuantizeConfig(method="bitsandbytes_nf4")
cfg.quantize_model(m, compute_device="cuda")
sd = m.state_dict()
qkeys = [k for k in sd if "quant_state" in k]
print(f"state_dict keys: {len(sd)}, quant_state keys: {len(qkeys)}")
# diffsynth 完整序列化契约：flatten -> (反)序列化 -> prepare shells -> unflatten -> assign load
tensors, metadata = cfg.flatten_state_dict(sd)
print(f"flatten: {len(tensors)} tensors, metadata={metadata}")
import io
buf = io.BytesIO()
torch.save({"tensors": tensors, "metadata": metadata}, buf)
buf.seek(0)
restored = torch.load(buf, map_location="cuda", weights_only=False)
sd2, metadata2 = restored["tensors"], restored["metadata"]
m2 = Toy().to("cuda", torch.bfloat16).eval()
cfg2 = QuantizeConfig(method="bitsandbytes_nf4", load_prequantized=True)
cfg2.prepare_for_prequantized_load(m2, compute_dtype=torch.bfloat16)
state = cfg2.unflatten_state_dict(sd2, metadata2)
m2.load_state_dict(state, assign=True)
with torch.no_grad():
    y1 = m(x); y2 = m2(x)
print(f"reload match: maxdiff={(y1-y2).abs().max().item():.2e}")
assert torch.allclose(y1, y2, atol=1e-5)
print("BNB_INTEGRATION_OK")
