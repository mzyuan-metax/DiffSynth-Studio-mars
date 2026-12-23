"""sageattention 注册到 diffsynth 注册表后真实管线冒烟（D=128 Wan2.1）"""
import os, time, sys
import torch, sageattention
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.core.attention import attention as am
from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig as WModelConfig
from diffsynth.utils.data import save_video

def sage_backend(q, k, v, q_pattern="b n s d", k_pattern="b n s d", v_pattern="b n s d", out_pattern="b n s d", dims=None, scale=None, is_causal=False, **kw):
    in_dtype = q.dtype
    out = sageattention.sageattn(q, k, v, tensor_layout="HND", sm_scale=scale, is_causal=is_causal)
    return out.to(in_dtype)  # sageattn 输出恒 fp16；bf16 管线需回退 dtype

register_attention_implementation("sage_attention", sage_backend, supports_causal=True)
am.ATTENTION_IMPLEMENTATION = "sage_attention"
print("ATTENTION_IMPLEMENTATION:", am.ATTENTION_IMPLEMENTATION, flush=True)

MID = "Wan-AI/Wan2.1-T2V-1.3B"
t0 = time.time()
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device="cuda",
    model_configs=[
        WModelConfig(model_id=MID, origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        WModelConfig(model_id=MID, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        WModelConfig(model_id=MID, origin_file_pattern="Wan2.1_VAE.pth"),
    ],
    tokenizer_config=WModelConfig(model_id=MID, origin_file_pattern="google/umt5-xxl/"),
    redirect_common_files=False,
)
print(f"[load] {time.time()-t0:.1f}s", flush=True)
t0 = time.time()
video = pipe(prompt="纪实摄影风格画面，一只活泼的小狗在绿茵茵的草地上迅速奔跑。",
             negative_prompt="色调艳丽，过曝，静态，细节模糊不清",
             seed=0, tiled=True, num_frames=9, num_inference_steps=5)
dt = time.time()-t0
save_video(video, "wan_sage_test.mp4", fps=15, quality=5)
print(f"[gen] {dt:.1f}s, 5 steps, {dt/5*1000:.0f} ms/step, frames={len(video)}", flush=True)
print("SAGE_PIPELINE_OK", flush=True)
