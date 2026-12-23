# DiffSynth-Studio-mars 移植/部署提示词

> 结构化操作规范（非技能文档）：覆盖环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo。
> 执行者按序完成各节；任一节失败即停并报告，不得跳节。

## 1. 环境检测

1. GPU 与驱动：`ht-smi` 确认 Mars GPU 在位且目标卡空闲（Process 段无进程）；忙则排队等待。
2. SDK：`cat /opt/hpcc/Version.txt` 确认 HTHPCC SDK ≥ 3.10.2.6；`/opt/hpcc/tools/cu-bridge` 在位。
3. 运行库：`LD_LIBRARY_PATH` 需含 `/opt/hpcc/lib`、`/opt/hpcc/htgpu_llvm/lib`、
   `/opt/hpcc/ompi/lib`（hcPyTorch 全局依赖 libmpi.so.40，缺失则 `import torch` 失败）。
4. Python：3.12 venv（`/opt/conda/bin/python3.12 -m venv <venv>` 或既有 venv）。

## 2. 下载源码

1. 本仓（移植仓）：`git clone https://github.com/mzyuan-metax/DiffSynth-Studio-mars.git`。
2. 上游参照（可选）：`git clone https://github.com/modelscope/DiffSynth-Studio.git`
   （基线 commit `7731c85`，版本 2.2.5；上游无 v2.x git tag，以 PyPI/commit 为准）。
3. 离线环境：源码 tar 包随 wheelhouse 一并带入；模型权重预下载至
   `$DIFFSYNTH_MODEL_BASE_PATH/<model_id>/<repo 文件结构>`
   （如 `~/diffsynth-models/AI-ModelScope/stable-diffusion-v1-5/...`）。

## 3. 编译

纯 Python 包，**无编译环节**。依赖 wheel 由 wheelhouse 提供（Mars 栈轮子：
hcPyTorch / torchvision / triton / flash-attn / flash-attn-3；通用轮子：transformers /
accelerate / peft / safetensors / modelscope 等），精确版本见 `mars/requirements.txt`。

## 4. 安装

```bash
bash mars/scripts/install_deps.sh <wheelhouse> <venv>     # 离线全量安装 + diffsynth 本体
source mars/scripts/env.sh                                 # 运行环境（SDK 路径/模型根目录/跳过下载）
```

环境变量要点（`mars/scripts/env.sh` 已固化）：`HPCC_PATH=/opt/hpcc`、
`LD_LIBRARY_PATH` 含 ompi、`DIFFSYNTH_MODEL_BASE_PATH`、`DIFFSYNTH_SKIP_DOWNLOAD=true`；
注意力后端可选 `DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch|flash_attention_2|flash_attention_3`。

## 5. 运行 Demo

```bash
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_sd15.py    # SD1.5 t2i 512×512 bf16
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_wan21.py   # Wan2.1-T2V-1.3B t2v 832×480 bf16
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_attn_compare.py   # FA2 vs SDPA 对拍
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_inductor_flex.py  # torch.compile / flex 验证
```

判过口径：输出有限值（finite）、图像/视频语义目检正确、显存峰值记录在案；
注意力对拍 FA2 vs SDPA 要求位一致（maxdiff=0）。测试完毕释放 GPU（确认 `ht-smi` 无遗留进程）。

## 6. 已知约束速查

详见 AGENTS.md §5/§7：`import diffsynth` 硬依赖 modelscope；Wan 管线离线需
`redirect_common_files=False`；FP8 硬件门控；FA3 进程间非确定（同 seed 均值漂移）；
inductor/flex 性能为负默认不启用；sageattention 需 head_dim=128 + 显式 env。