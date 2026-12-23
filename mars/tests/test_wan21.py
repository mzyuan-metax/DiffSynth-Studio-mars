"""Wan2.1-T2V-1.3B 真卡冒烟测试（Mars GPU / DiffSynth-Studio 2.2.5）"""
import os, time
import torch
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.utils.data import save_video

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
STEPS = int(os.environ.get("TEST_STEPS", "30"))
NUM_FRAMES = int(os.environ.get("TEST_FRAMES", "33"))

t0 = time.time()
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="Wan2.1_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id=MODEL_ID, origin_file_pattern="google/umt5-xxl/"),
    redirect_common_files=False,  # 离线环境：直接用 Wan-AI 仓库原始 .pth，不重定向到转换版 safetensors 仓库
)
print(f"[load] {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
video = pipe(
    prompt="纪实摄影风格画面，一只活泼的小狗在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，两只耳朵立起，神情专注而欢快。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    seed=0, tiled=os.environ.get("TEST_TILED", "1") == "1",
    num_frames=NUM_FRAMES,
    num_inference_steps=STEPS,
)
dt = time.time() - t0
out = os.environ.get("TEST_OUT", "wan21_test.mp4")
save_video(video, out, fps=15, quality=5)
print(f"[gen] {dt:.1f}s, {STEPS} steps, {NUM_FRAMES} frames, {dt/max(STEPS,1)*1000:.0f} ms/step")
print(f"[out] {out}, frames={len(video)}")
print(f"[mem] peak_allocated={torch.cuda.max_memory_allocated()/1024**3:.2f} GB, reserved={torch.cuda.max_memory_reserved()/1024**3:.2f} GB")
print("WAN21_SMOKE_OK")