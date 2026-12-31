# DiffSynth-Studio-mars

[English](README.md)

## 1. 概述

DiffSynth-Studio 是 ModelScope 团队的扩散模型推理/训练一体化框架。能力覆盖：

1. 图像（Qwen-Image、Flux、SD/SDXL、HiDream、Z-Image、MiniMax-H3 等）、视频
   （Wan2.x、LTX2、MAGI-2、Vidu S3 等）、音频/音乐（ACE-Step、MiniMax-Music3
   等）百余个模型。
2. 内置显存管理（offload/disk/量化）与 LoRA。
3. 分布式训练/推理（FSDP2/序列并行/专家并行）。
4. 可插拔注意力后端。

本仓库将其移植到 **Mars HTHPCC 计算栈**：

1. **零源码修改**（上游代码设备中立：纯 PyTorch、`torch.cuda` 标准命名空间、
   零 CUDA 扩展）。
2. 依赖栈对齐完成。
3. 已在真实 Mars GPU 上完成主路径与注意力/量化/Triton kernel 验证。

> 上游源：[modelscope/DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)（Apache-2.0）。

**版本**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.2.5 | 上游全量模型 zoo 零修改移植；Mars 依赖栈对齐；SD1.5 / Wan2.1 真卡冒烟、FA2/FA3/SDPA 注意力、hcTriton kernel、INT8/4-bit 量化路径验证 |

## 2. 特性

**支持**：
- 推理主路径：bf16/fp16 计算；注意力后端 torch SDPA、FlashAttention-2、FlashAttention-3
  （`DIFFSYNTH_ATTENTION_IMPLEMENTATION` 切换；FA2 与 SDPA 数值位一致）
- 模型管线：SD1.5 / SDXL / Wan2.x 等纯 PyTorch 管线真卡验证；模型 zoo 全量为上游纯 PyTorch 实现
- 显存管理：CPU/disk offload（`ModelConfig` vram_config）、VRAM 限制
- 多卡并行：CFG 并行 / Ulysses 序列并行（经 `mars/plugins/mars_dist_groups.py` 兼容插件，Wan2.1 2 卡 1.55x）
- 量化：**INT8（w8a8/w8a16，torchao）已验证可用**；entropack（eager 回退）；4-bit NF4/FP4
  （经 [bitsandbytes-mars](https://github.com/mzyuan-metax/bitsandbytes-mars) API 面验证）
- Triton kernel 路径：hcTriton 编译并参考对拍（RoPE/MoE 等上游 kernel）
- 注意力后端扩展：SageAttention / xformers 条件可接（head_dim=128 等约束与回退配方见
  `mars/reports/attention-backends.md`）

**不支持 / 已知限制**：
- FP8 量化路径（`torch._scaled_mm` fp8、DeepGEMM fp8/fp4）：硬件无 FP8 MMA（硬件门控）；
  INT8 量化不受影响（见上）
- FlashAttention-4（`flash_attn.cute`）：CuTe DSL 依赖 NVIDIA 工具链，不可接；等价能力由
  FlashAttention-3 覆盖
- entropack GPU 编解码（cupy）：eager 回退，功能完整、解码性能受限
- deepspeed / LoRA 全参训练：**待移植项**（本期范围外，见 AGENTS.md 待移植清单）
- ComfyUI 集成：待调研项（独立课题）
- torch.compile / flex_attention：链路可用但性能为负（编译小层 ~200x 慢于 eager、flex ~3000x
  慢于 SDPA），默认不启用（生产路径 SDPA/FA2）

## 3. 功能

核心功能：扩散模型推理管线（t2i / t2v / i2v / 音频）、LoRA 加载与合并、模型权重转换、
量化加载、显存分载、分布式并行（FSDP2/Ulysses/EP）、训练 runner（脚本在位，真卡验证待移植）。

**测试覆盖情况**（五类覆盖，项目有什么测什么；清单见 `mars/reports/`，测试代码见 `mars/tests/`，一键复现 `bash mars/scripts/run_all_tests.sh`（13/13 PASS））：

| 覆盖类别 | 状态 | 覆盖率 |
|---|---|---|
| 算子 | 已覆盖（注意力后端 / Triton kernel / 量化 matmul / 并行通信） | **12/17 = 71%**，见 `mars/reports/ops-coverage.md` |
| 函数 API | 已覆盖（管线 / ModelConfig / 量化配置 / 注意力注册表 / 分布式） | **8/10 = 80%**，见 `mars/reports/api-coverage.md` |
| 命令行参数 | 不适用（上游无 CLI 可执行入口；示例脚本归函数 API 覆盖） | — |
| 服务 API 接口 | 不适用（非服务形态） | — |
| Web 界面 | 不适用（WebUI 为独立上游仓库） | — |

## 4. 提示词

完整移植/部署提示词见 [mars/PROMPT.md](mars/PROMPT.md)（覆盖环境检测、下载源码、编译、安装、
运行 Demo 的结构化规范文档）。

## 5. 编译

纯 Python 包，无编译环节：

```bash
pip install .
```

前置条件：Python ≥ 3.10 与 Mars HTHPCC 软件栈就绪（硬件/软件门槛见第 8 节 Requirements）。

## 6. 验证

```bash
source mars/scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_sd15.py          # SD1.5 t2i 冒烟
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_wan21.py         # Wan2.1-T2V-1.3B t2v 冒烟
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_attn_compare.py  # FA2 vs SDPA 对拍
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_inductor_flex.py # torch.compile / flex 验证
```

测试条件：Mars GPU 真卡 + 离线 wheelhouse 环境 + 预下载模型权重（`DIFFSYNTH_MODEL_BASE_PATH`
布局）。逐项测试数据与方法见 AGENTS.md §6。

## 7. 运行（Demo）

```bash
source mars/scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_sd15.py   # 512×512 bf16，50 步
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_wan21.py  # 832×480 bf16 tiled，33 帧
```

- Demo 案例：`mars/tests/` 全部脚本（管线冒烟 / 注意力对拍 / Triton kernel / 量化路径）；
  上游 `examples/` 全量示例（每模型推理/低显存/训练脚本）
- 模型：SD1.5、Wan2.1-T2V-1.3B 真卡验证；模型 zoo 全量见上游文档
- 性能概要：SD1.5 50 步 ~9s（175 ms/step，峰值 2.5GB）；Wan2.1 30 步 ~54s
  （1.5 s/step，峰值 23.8GB）；FA2 与 SDPA 速度相当；roofline 分析与优化空间见
  [mars/OPS.md](mars/OPS.md)

## 8. Requirements

- **硬件**：Mars GPU（Mars HTHPCC 兼容卡）
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6；驱动就绪；Python ≥ 3.10（验证环境 3.12）
- **关键依赖**（精确版本锁定见 [mars/requirements.txt](mars/requirements.txt)，
  离线安装脚本 [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（hcPyTorch） | 2.13.0 | Mars GPU 计算后端（`torch.cuda` 命名空间） |
| [torchvision-mars](https://github.com/mzyuan-metax/torchvision-mars) | 0.25.0 | 图像算子 |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | FA2 注意力后端 |
| [flash-attn-3-mars](https://github.com/mzyuan-metax/flash-attn-3-mars) | 3.1.0 | FA3 注意力后端（可选，装上后自动优先级高于 FA2） |
| [triton-mars](https://github.com/mzyuan-metax/triton-mars) | 3.6 | hcTriton kernel 后端 |
| [bitsandbytes-mars](https://github.com/mzyuan-metax/bitsandbytes-mars) | 0.45.2 | 4-bit/INT8 量化（可选） |
| transformers / accelerate / peft / safetensors / modelscope 等 | 见 requirements.txt | 通用依赖 |

## 9. Release 情况

各版本以 tag 发布，预编译纯 Python wheel 附件见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，上游）；若对您的研究有帮助，请引用原始工作
（见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.