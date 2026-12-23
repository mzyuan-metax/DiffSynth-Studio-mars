"""SD1.5 t2i 真卡冒烟测试（Mars GPU / DiffSynth-Studio 2.2.5）"""
import os, time, sys
import torch
from diffsynth.core import ModelConfig
from diffsynth.pipelines.stable_diffusion import StableDiffusionPipeline

MODEL_ID = "AI-ModelScope/stable-diffusion-v1-5"
STEPS = int(os.environ.get("TEST_STEPS", "50"))
DTYPE = torch.bfloat16 if os.environ.get("TEST_DTYPE", "bf16") == "bf16" else torch.float16

t0 = time.time()
pipe = StableDiffusionPipeline.from_pretrained(
    torch_dtype=DTYPE,
    device="cuda",
    model_configs=[
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="text_encoder/model.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="unet/diffusion_pytorch_model.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id=MODEL_ID, origin_file_pattern="tokenizer/"),
)
print(f"[load] {time.time()-t0:.1f}s, dtype={DTYPE}", flush=True)

t0 = time.time()
image = pipe(
    prompt="a photo of an astronaut riding a horse on mars, high quality, detailed",
    negative_prompt="blurry, low quality, deformed",
    cfg_scale=7.5,
    height=512,
    width=512,
    seed=42,
    rand_device="cuda",
    num_inference_steps=STEPS,
)
dt = time.time() - t0
image.save(os.environ.get("TEST_OUT", "sd15_test.png"))
import numpy as np
arr = np.asarray(image)
print(f"[gen] {dt:.1f}s, {STEPS} steps, {dt/STEPS*1000:.0f} ms/step")
print(f"[out] shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}, mean={arr.mean():.2f}")
print(f"[mem] peak_allocated={torch.cuda.max_memory_allocated()/1024**3:.2f} GB, reserved={torch.cuda.max_memory_reserved()/1024**3:.2f} GB")
assert torch.isfinite(torch.tensor(arr.mean())).all()
print("SD15_SMOKE_OK")