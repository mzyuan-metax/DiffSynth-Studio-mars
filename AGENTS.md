# AGENTS.md — DiffSynth-Studio-mars

## 1. 仓库概述

- **项目**：DiffSynth-Studio（扩散模型推理/训练框架）到 Mars HTHPCC 的移植。
- **上游基线**：`modelscope/DiffSynth-Studio` commit `7731c85`（版本 2.2.5）。
  注意上游 git 无 v2.x tag（最后 tag 为 v1.1.9），版本以 PyPI/commit 为准。
- **Mars 版本标识**：`diffsynth2.2.5-hpcc3.10.2.6`。
- **目标栈**：Mars HTHPCC（htcore 架构）；hcPyTorch 2.13（`torch.cuda` 命名空间原生兼容）、
  hcTriton 3.6、flash-attention-mars 2.6.3、hccl。
- **移植形态**：**零源码修改**（上游设备中立：纯 PyTorch、无 CUDA 扩展、无厂商标识 token），
  移植工作 = 依赖栈对齐 + 离线环境 + 真卡验证。本仓增值 = 文档 + `mars/` 目录
  （reports 覆盖清单 / tests 测试代码 / scripts / PROMPT / requirements）。
- **分支布局**：`main`（基线）。

## 2. 迁移规则与工具

- 无符号替换/命名适配（上游 0 处厂商栈标识 token，0 个 .cu/.cpp 文件）。
- 依赖映射（Mars 栈对应物）：

| 上游依赖 | Mars 对应 | 状态 |
|---|---|---|
| torch>=2.0 | hcPyTorch 2.13.0+mars3.10.2.6（cp312） | ✅ 现成 wheel |
| torchvision | torchvision-mars 0.25.0+mars | ✅ 现成 wheel |
| flash_attn（可选加速） | flash-attention-mars 2.6.3+mars | ✅ 现成 wheel，自动选中 |
| flash_attn_3（可选） | flash-attn-3-mars（v3.1.0 为 HCFLASH 原生内核代际） | ✅ 已装并验证（装上后自动优先级高于 FA2；进程间非确定，见 §5） |
| triton | triton-mars（hcTriton）3.6.0+mars | ✅ 现成 wheel |
| torchaudio（audio extra） | torchaudio-mars 2.4.1+mars | ✅ 现成 wheel |
| bitsandbytes（quant extra） | **bitsandbytes-mars**（官方 org 已发布：上游源码原生构建版，ctypes 共享库不链接 torch） | ✅ 官方仓已发布；diffsynth 集成另经纯 PyTorch API 兼容变体验证（见 §6） |
| entropack>=0.1.7 | entropack 0.1.10（py3-none-any；cupy GPU 编解码不可用→eager 回退） | ⚠️ 功能可用 |
| torchao>=0.16 | torchao 0.16/0.18（int8 可用；int4 需 mslk 不可用） | ⚠️ 部分 |
| transformers / accelerate / peft / modelscope / safetensors / einops / imageio / ftfy / pandas | 通用 wheel（py3-none-any / manylinux cp312） | ✅ |
| deepspeed（training extra） | 未移植 | ⏸ 待移植项（见 §7 清单）；训练并行走 FSDP2 原生路线 |
| sageattention / xformers | sageattention-mars / xformers-mars | ⚠️ 条件可接（head_dim=128 约束 / 委派 flash_attn 无增益；配方见 `mars/reports/attention-backends.md`） |
| FA4（flash_attn.cute）/ HF kernels | 无 Mars 对应（CuTe DSL 依赖 NVIDIA 工具链） | ❌ 不接；等价能力由 flash-attn-3-mars 覆盖 |

- 通用符号替换工具不适用（无厂商源码）；参照技能 `mars-hpcc-offline-build`（离线环境底座）。

## 3. 目录结构

- `diffsynth/` — 上游包（零修改）：core（attention 注册表/量化框架/显存管理/分布式）、
  models（130+ 纯 PyTorch 模型）、pipelines（37 条管线）、diffusion（训练/调度）
- `examples/` — 上游全量示例（每模型 推理/低显存/训练）
- `docs/` — 上游文档（Setup/GPU_support/Quantization/VRAM_management 等）
- `ComfyUI/` — 上游 ComfyUI 集成文档/工作流（ComfyUI 本体上 Mars 为独立课题）
- `mars/` — **移植统一目录**（§6A 规范）：
  - `README.orig.md` / `README.orig.zh.md` — 上游 README 备份
  - `PROMPT.md` — 移植/部署提示词（README「提示词」节入口）
  - `requirements.txt` — 验证环境精确版本锁定（单一事实源，含 mars 栈 SDK 后缀）
  - `reports/` — 五类覆盖清单（`ops-coverage.md` / `api-coverage.md`）+
    `attention-backends.md`（注意力后端集成方案：注册表契约/逐后端配方/wheel 清单/FA4 结论）
  - `tests/` — 测试代码（可复现）：管线冒烟 / 注意力对拍 / Triton kernel / 量化路径 /
    inductor+flex 验证
  - `scripts/` — `env.sh`（运行环境）、`install_deps.sh`（离线感知依赖安装）
  - `plugins/` — `mars_dist_groups.py`（new_group 式并行组兼容插件，绕过 hccl split_group/device_id 缺口）

## 4. 构建指南

纯 Python 安装，无编译。离线真卡环境（air-gapped）搭建口径：

```bash
# 1) conda-py312（来自官方 hpcc-pytorch 包 .layerspec/conda-py312-x86_64.tar）
tar -C /opt -xf conda-py312-x86_64.tar          # 需 root
/opt/conda/bin/python3.12 -m venv ~/diffsynth-venv

# 2) 离线装 Mars 栈（--no-index --find-links 轮子目录）
pip install --no-index --find-links <wheels> \
  torch-2.13.0+mars*.whl triton-3.6.0+mars*.whl \
  torchvision-0.25.0+mars*.whl flash_attn-2.6.3+mars*.whl

# 3) 通用依赖 + diffsynth 本体
pip install --no-index --find-links <wheels> transformers accelerate peft safetensors \
  einops imageio imageio-ffmpeg ftfy pandas modelscope modelscope-hub requests cryptography \
  entropack dahuffman bitsandbytes（=bitsandbytes-mars wheel）
pip install --no-index --no-deps .               # diffsynth 本体
```

运行环境（`mars/scripts/env.sh` 固化）：

```bash
export HPCC_PATH=/opt/hpcc
export CUCC_PATH=/opt/hpcc/tools/cu-bridge
export HPCC_CLANG_PATH=/opt/hpcc/htgpu_llvm/bin
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:<venv>/torch/lib:$LD_LIBRARY_PATH
export DIFFSYNTH_MODEL_BASE_PATH=$HOME/diffsynth-models   # 离线模型根目录
export DIFFSYNTH_SKIP_DOWNLOAD=true
# 可选：export DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch|flash_attention_2|flash_attention_3
```

模型权重布局：`$DIFFSYNTH_MODEL_BASE_PATH/<model_id>/<repo 文件结构>`
（如 `~/diffsynth-models/AI-ModelScope/stable-diffusion-v1-5/unet/...`），
`ModelConfig(model_id=..., origin_file_pattern=...)` 离线直接解析。

## 5. 已知问题与规避

- **`import diffsynth` 硬依赖 modelscope**：`core/data/unified_dataset.py` 顶层
  `from modelscope import dataset_snapshot_download`（经 `core/__init__` 链入）。
  离线环境必须装 modelscope + modelscope-hub（+ requests/cryptography）；本地路径模型
  不触发下载，但 import 即需要包存在。
- **libmpi.so.40**：hcPyTorch 全局依赖 MPI 运行库——`LD_LIBRARY_PATH` 必含
  `/opt/hpcc/ompi/lib`，否则 `import torch` 即失败。
- **注意力后端自动探测**：缺省优先级 `customized_fa_kernel → FA4 → FA3 → FA2 → xformers → torch`；
  仅装 flash-attention-mars 时自动选中 `flash_attention_2`；加装 flash-attn-3-mars 后自动切换为
  `flash_attention_3`（顶替 FA4 生态位，2026-12-23 实测）。FA4 探测 `flash_attn.cute`
  （NVIDIA CuTe DSL）不存在→自动跳过。
- **transformers 版本**：上游未锁版本；ltx25 等模型引用 transformers 5.x 行为。本环境用
  5.25.1（与 sglang-mars 栈同代）；nexusgen 需 4.49（extra 场景，未验证）。
- **entropack 默认 lowvram**：2.2.x 默认 lowvram 策略为 `entropack_int8raw`；Mars 上
  entropack 走 eager 回退（无 cupy），dynamic 模式每次 forward 解量化，小层实测 ~7.6x
  减速。**Mars 建议 vram_config 用 disk offload**（实测可用）或 torchao int8 / bitsandbytes-mars NF4。
- **torchao int4_w4a16 不可用**：torchao 0.16/0.18 的 Int4WeightOnly 路径要求 `mslk>=1.0`
  （PyPI 仅占位包 0.0.0，真包未公开发布）→ 4-bit 需求走 bitsandbytes-mars。
- **FA3 后端进程间非确定**：装 flash-attn-3-mars 后自动优先级高于 FA2（顶替 FA4 生态位）；
  同 seed 同输入跨进程生成均值漂移 ±1/255（扩散混沌放大 bf16 舍入差，内核层非位确定）。
  需要可复现输出的场景用 `DIFFSYNTH_ATTENTION_IMPLEMENTATION=flash_attention_2`（FA2≡SDPA 位一致）。
- **inductor/flex 性能为负**：torch.compile 代码生成链路正确（与 eager 位一致）但小层前向
  ~200x 慢于 eager；flex_attention 数值正确（bf16 容差级）但 causal 前向 ~3000x 慢于 SDPA。
  结论：验证通过、**默认不启用**（生产路径 SDPA/FA2）；上游 `compatibility_mode` 旁路可用。
- **多卡并行已由 `mars/plugins/mars_dist_groups.py` 解锁**：hcPyTorch c10d→hccl 有两处缺口
  （`init_process_group(device_id=...)` 后 `new_group` SIGSEGV；`init_device_mesh→split_group`
  SIGSEGV）。参考 vllm-omni USP 的 `new_group(ranks)` 模式，插件剥离 device_id 并以 new_group
  等价建模 `(cfg, sequence)` 网格，零上游源码修改。CFG 并行 1.55x / SP 1.43x（详见 mars/OPS.md §3）。
- **`WanVideoPipeline.from_pretrained` 默认 `redirect_common_files=True`**：会把
  `models_t5_umt5-xxl-enc-bf16.pth` / `Wan2.1_VAE.pth` 重定向到
  `DiffSynth-Studio/Wan-Series-Converted-Safetensors` 仓库的转换版 safetensors；
  离线环境只有 Wan-AI 原始仓库时 glob 落空 → `Cannot detect the model type. File: []`。
  规避：传 `redirect_common_files=False`（本仓 `mars/tests/test_wan21.py` 已固化），
  或预置转换版仓库权重。SD/Flux 等管线无此重定向。

## 6. 验证状态

环境：Mars GPU 真卡（2×，64GB），hcPyTorch 2.13.0+mars3.10.2.6，py312 venv，
transformers 5.25.1 / accelerate 1.12.0 / peft 0.22.0 / torchao 0.16 / entropack 0.1.10 /
bitsandbytes-mars 0.51.0（2026-12-20）。

- **P0 import/设备**：`import diffsynth` 零补丁通过；`torch.cuda.is_available()=True`、
  设备名 Mars 系 GPU、capability (8,0)、63.6GB 可见 ✅
- **注意力**：缺省自动选中 `flash_attention_2`；FA2 vs torch SDPA 对拍 6 组
  （B/H/S/D × bf16/fp16，S=512–2048）：**maxdiff=0.00e+00（位一致）**，速度相当
  （0.92–1.01x）——两后端在 Mars  lowered 至同一 SDK 路径 ✅
- **hcTriton kernel**：vidu_s3 RoPE（build_phases + rotate，split-half 语义参考对拍
  maxdiff=7.8e-3，bf16 舍入级）✅；magi2 sigmoid_affine（wrap_triton 路径）maxdiff=0 ✅；
  JIT 编译 0.2–1s/kernel ✅
- **量化**：torchao int8_w8a16/int8_w8a8 ✅（rel err ~1e-2）；entropack eager 回退 ✅
  （功能完整、dynamic forward ~7.6x 减速@toy）；bitsandbytes-mars NF4/FP4 ✅
  （序列化契约往返 maxdiff=0，见 bitsandbytes-mars 仓）
- **管线冒烟**：
  - **SD1.5 t2i 512×512 bf16（Mars GPU 单卡，2026-12-22）✅**：加载 4.5s；50 步 8.8s
    （175 ms/step，it/s 从 1.25 爬升至 14.5）；峰值显存 2.50GB allocated / 2.85GB reserved；
    输出 512×512×3 uint8（mean=89.66，finite）；目检 "astronaut riding a horse on mars"
    语义正确、无伪影。
  - **Wan2.1-T2V-1.3B t2v 832×480 bf16 tiled 33 帧（Mars GPU 单卡，2026-12-22）✅**：
    加载 13.8s（T5 umt5-xxl bf16 10.8GB + DiT + VAE 全驻留显存）；30 步 53.9s
    （1.5 s/step 稳态）；峰值显存 23.81GB；输出 33 帧 mp4；抽帧目检「小狗在绿茵草地
    奔跑」语义正确。注意需 `redirect_common_files=False`（见 §5）。
- **FA3 后端（2026-12-23，flash-attn-3-mars 3.0.0+mars 装后验证）✅/⚠️**：强制
  `DIFFSYNTH_ATTENTION_IMPLEMENTATION=flash_attention_3` 与自动选择（装 FA3 后自动=FA3）
  均 SD15 冒烟通过（20 步 ~4s，~200 ms/step 与 FA2 相当）；**进程间非确定**（同 seed 两次
  运行均值 88.05 / 87.29，±1/255 漂移）——复现场景用 FA2（见 §5）。
- **inductor / flex_attention（2026-12-23）✅ 正确性 / ❌ 性能**：torch.compile 小层
  与 eager 位一致（maxdiff=0，首调用含编译 5.1s）但稳态前向 4.1ms vs eager 0.02ms；
  flex causal/full 数值正确（maxdiff 3.9e-3 / 2.0e-3，bf16 容差级）但 causal 前向
  183.6ms vs SDPA 0.06ms（~3000x）。结论：链路可用、性能为负、默认不启用。
- **注意力后端集成调研（2026-12-23）**：sageattention-mars / xformers-mars /
  flash-attn-3-mars / flashinfer-mars / spargeattn-mars 逐后端结论与接入配方见
  `mars/reports/attention-backends.md`（FA3 首选已实证；FA4 不可接，CuTe DSL 依赖
  NVIDIA 工具链）。
- **量化/稀疏注意力深度真卡评测（2026-12-23）**：`mars/reports/quant-attn-deep-eval.md`
  ——flashinfer-mars 0.2.6 JIT 编译失败（`prefill_utils.cuh` KTraits 模板 20 错）；
  sageattention-mars 2.0.1（D=128, rel ~1.3%, S=14040 195ms/6.2 TFLOPS=0.05x，输出恒 fp16
  + GQA 约束）与 spargeattention-mars 2.0.1（D=128 NHD, rel ~48%, 127ms/9.5 TFLOPS=0.07x）
  均严重负加速 → **全部不接入**；生产路径维持 SDPA/FA2/FA3（位一致 136 TFLOPS）。

- **性能分析（2026-12-23）**：roofline 微基准（matmul 224/240 TFLOPS=93%、SDPA@Wan 形状
  136=57%、conv 87=36%、带宽 1419 GB/s）+ 端到端归因（SD1.5 launch-bound ~0.05% 峰值；
  Wan MFU ~28%、注意力占步时 ~35%）+ 已排除伪优化（dtype/VAE tiling/compile/后端切换）——
  全文 mars/OPS.md。
- **多卡并行解锁（2026-12-23）**：`mars/plugins/mars_dist_groups.py`（new_group 式网格 +
  剥离 device_id）实测 Wan2.1 20 步：CFG 并行 1251 ms/step（**1.55x**）、Ulysses SP
  1352 ms/step（1.43x），单卡基线 1939 ms/step；rank0 峰值显存均 23.81GB。
- **长序列注意力 / flashinfer 对拍（2026-12-23）**：S=14040 H=12 D=128 bf16 下 SDPA /
  FA2 / FA3 三后端 **8.9ms / 136 TFLOPS / maxdiff=0（位一致）**；flashinfer-mars 0.2.6
  `single_prefill_with_kv_cache` JIT 编译失败（`prefill_utils.cuh` KTraits 模板 20 错，
  htcore1000），且 ragged/paged API 与 dense 契约失配 → 不接入。详见 mars/OPS.md §4。

- **全功能覆盖一键复跑（2026-12-23 收尾）**：`bash mars/scripts/run_all_tests.sh`
  **13/13 PASS**（SD1.5 / Wan2.1 / FA2-SDPA / hcTriton / torchao / entropack / bitsandbytes /
  inductor-flex / S=14040 长序列 / 量化稀疏注意力 / roofline / 2-GPU CFG / 2-GPU SP），
  原始日志 `mars/tests/last_run.log`。

### 6A. 功能测试闭环与 runner 记录（2026-12-25，§5A；AGENTS 承载不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-25 | 一键 runner 入库（`mars/tests/run_all.sh`）+ 真机终验 | **13/13 PASS** | flock 排队包装 `mars/scripts/run_all_tests.sh`（13 检查含 2-GPU CFG/SP）；**GPU 纪律旋钮**：单卡步 `DIFFSYNTH_TEST_GPU`（默认 1）、双卡步 `DIFFSYNTH_TEST_GPUS`（默认 0,1）——套件原硬编码 `CUDA_VISIBLE_DEVICES=0` 与 GPU1 纪律冲突，旋钮化后零行为变化；env.sh `set -u` 下 LD_LIBRARY_PATH 未预设会崩——wrapper 预置空值修复；测毕 ht-smi 复核释放 |
| 2026-12-25 | 四态清单复核 | 在位 | ops 12/17=71% + api 8/10=80%（CLI/服务/Web 三类不适用，分母口径头部声明）；README 中英双版十节 |

### 测试覆盖明细

五类覆盖清单（支持/不支持 + 原因 + 覆盖率）：`mars/reports/ops-coverage.md`（算子，
12/17=71%）、`mars/reports/api-coverage.md`（函数 API，8/10=80% + 第三桶未覆盖清单）；
CLI / 服务 API / Web 界面三类不适用（上游无 CLI 可执行入口、非服务形态、WebUI 为独立仓）。
测试代码：`mars/tests/`（一键复现，运行条件见 `mars/PROMPT.md` §5）。

## 7. 已知限制/边界

- **FP8 硬件门控（但 INT8 量化已支持）**：Mars GPU 无 FP8 MMA——`minimax_h3_dit_vdn_fp8`、
  `core/vram/layers.py` 的 `torch._scaled_mm` fp8 路径、DeepGEMM fp8/fp4（SM90/100 专用）
  不可用，相关模型走 bf16。**INT8 量化不受影响且已验证**：torchao w8a8/w8a16（rel err ~1e-2）、
  entropack int8（eager 回退）、bitsandbytes API 面 INT8 GEMM（原生构建经 cublasLt→hcBLASLt
  适配头落 IMMA 路径）；4-bit NF4/FP4 经 bitsandbytes-mars API 面验证（序列化往返 maxdiff=0）。
- **entropack GPU 编解码**（cupy RawKernel）不可用→eager 回退；压缩/解压功能完整，
  性能受限（生态缺口类；kernel 经 cu-bridge 实做为潜在净增益项，需先解决 cupy 替身，未立项）。
- **注意力后端边界**：FA2/FA3/SDPA 已验证（FA2≡SDPA 位一致可复现；FA3 进程间非确定）；
  sageattention-mars / spargeattention-mars / flashinfer-mars 深度评测均不接入（详见
  `mars/reports/quant-attn-deep-eval.md`）；xformers-mars 可接但无性能增益；FA4/HF kernels
  不接（CuTe DSL 依赖 NVIDIA 工具链，等价能力 FA3 覆盖）。配方见 `mars/reports/attention-backends.md`。
- **torch.compile/flex_attention**：已验证（正确性过、性能为负）——默认不启用，
  生产路径 SDPA/FA2；上游 `compatibility_mode` 旁路可用。

### 待移植 / 待调研项（非缺口，排期项）

- [ ] **deepspeed 训练路径**（`[training]` extra）：训练专用，暂不移植；训练并行备选
      accelerate + FSDP2 原生路线（亦待真卡验证）
- [ ] **LoRA / 全参训练真卡验证**：examples/ 脚本在位；与 deepspeed 同列训练工作线
- [ ] **ComfyUI 集成**（DiffSynth-ComfyUI 节点包）：ComfyUI 本体上 Mars 为独立课题，待调研
- [ ] **其余模型管线扩展**：Flux/Qwen-Image/HiDream/MiniMax-H3/音频系等（api-coverage 第三桶）
- [x] **分布式 CFG / Ulysses SP 解锁**：`mars/plugins/mars_dist_groups.py`（new_group 式），
      Wan2.1 2 卡 1.55x / 1.43x 实测通过（证据：mars/OPS.md §3、commit 见 Projects 版本状态）
- [ ] **分布式 FSDP2 / EP 扩展验证**（同一插件的 (cfg, sequence) 网格外新增轴）
- [x] **长序列注意力后端深度评测**：SDPA/FA2/FA3 同速位一致（136 TFLOPS）；flashinfer JIT 失败、
      sage/sparge 严重负加速（0.05x/0.07x）→ 不接入，结论入 `mars/reports/quant-attn-deep-eval.md`
- [ ] **长序列 dense FA kernel 效率提升**（57%→~90%）：需 SDK 侧 htcore 原生 dense FA 优化，
      或 sage/sparge 内核后续性能迭代达 ≥SDPA 后重评
- [ ] **INT8 W8A8 DiT 真规模性能实测**（480 TOPS = 2x BF16 峰值；功能面已验证）
- [ ] **entropack kernel cu-bridge 实做**（净增益候选，需先解决 cupy 替身）

## 8. 相关技能

- `mars-hpcc-offline-build`（离线真卡环境底座）
- `mars-hpcc-torch`（框架级移植方法论；本仓为其「应用层零修改」特例）
- `mars-hpcc-github`（仓库/发布规范）
- `mars-hpcc-flash-attention` / `mars-hpcc-triton` / `mars-hpcc-torchvision` / `mars-hpcc-torchaudio`（依赖栈）