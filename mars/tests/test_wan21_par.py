"""Wan2.1-T2V-1.3B 多卡并行冒烟+计时（torchrun 启动；PAR_MODE=cfg|sp）"""
import os, sys
# mars 插件：new_group 式并行组建模（绕过 hccl split_group 缺口，见 mars/OPS.md §3）
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (os.path.join(_HERE, "plugins"), os.path.join(os.path.dirname(_HERE), "plugins")):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break
import mars_dist_groups  # noqa: F401  (install patch on import)

import time
import torch
import torch.distributed as dist
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig, CFGParallelConfig
from diffsynth.utils.data import save_video

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
STEPS = int(os.environ.get("TEST_STEPS", "20"))
MODE = os.environ.get("PAR_MODE", "cfg")

pc = ParallelConfig(
    sequence=SequenceParallelConfig() if MODE == "sp" else None,
    cfg=CFGParallelConfig() if MODE in ("cfg", "cfgsp") else None,
)
if MODE == "cfgsp":
    pc = ParallelConfig(sequence=SequenceParallelConfig(), cfg=CFGParallelConfig())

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
    redirect_common_files=False,
    parallel_config=pc,
)
if dist.get_rank() == 0:
    print(f"[load] {time.time()-t0:.1f}s, mode={MODE}", flush=True)

t0 = time.time()
video = pipe(
    prompt="纪实摄影风格画面，一只活泼的小狗在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，两只耳朵立起，神情专注而欢快。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    seed=0, tiled=True, num_frames=33, num_inference_steps=STEPS,
)
dt = time.time() - t0
if dist.get_rank() == 0:
    out = os.environ.get("TEST_OUT", f"wan21_par_{MODE}.mp4")
    save_video(video, out, fps=15, quality=5)
    print(f"[gen] {dt:.1f}s, {STEPS} steps, {dt/STEPS*1000:.0f} ms/step, mode={MODE}", flush=True)
    print(f"[mem] rank0 peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GB", flush=True)
    print(f"WAN21_PAR_OK mode={MODE}", flush=True)
dist.barrier()