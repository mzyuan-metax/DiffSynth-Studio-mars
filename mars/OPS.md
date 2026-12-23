# OPS — 性能分析与优化空间（Mars GPU 真卡实测）

> 测量环境：Mars GPU 真卡（2×，64GB HBM2e），hcPyTorch 2.13.0+mars3.10.2.6，SDK 3.10.2.6。
> 峰值基准（规格书）：BF16/FP16 **240 TFLOPS**、INT8 480 TOPS、HBM 读带宽实测基线 1465 GB/s、104 SM / warp 64。
> 复现脚本：`mars/tests/`（`perf_micro.py` / `test_long_attn.py` / `test_wan21_par.py`）。

## 1. Roofline 微基准（算力面结论）

| 微基准 | 实测 | 占峰值 | 结论 |
|---|---|---|---|
| bf16 matmul 4096² | 198 TFLOPS | 83% | 接近 roofline |
| bf16 matmul 8192² | **224 TFLOPS** | **93%** | SDK matmul 优秀，无优化空间 |
| SDPA / FA2 / FA3 @ Wan 形状 (1,12,14040,128) bf16 | **8.9 ms / 136 TFLOPS**（三后端位一致） | 57% | 中等空间；FA2/FA3 非杠杆 |
| conv2d 2×320×64×64 k3（SD1.5 UNet 主力形状） | 87 TFLOPS | 36% | **conv 是弱项**（conv-heavy 管线受害） |
| 2GB bf16 reduce（读带宽） | 1419 GB/s | ~97% 基线 | 带宽达标 |

## 2. 端到端瓶颈归因

### SD1.5 t2i 512×512（175–198 ms/step）

- 有效算力 ≈ 0.1 TFLOPS（**峰值的 ~0.05%**）→ **完全 launch/overhead-bound**：
  UNet 数百个小 kernel + 每步 Python 调度开销主导，非 FLOP/带宽瓶颈。
- dtype：fp16 193 ms/step vs bf16 198 ms/step（同条件 20 步）→ **无差异**。
- 注意力后端：FA2≡SDPA（位一致、同速）；FA3 相当 → 后端选择不是杠杆。
- 优化空间：仅结构性手段——denoise step 图捕获（hcGraph）、kernel 融合、batch>1 多图；
  torch.compile 在 Mars 性能为负（小层 ~200x 慢，见 AGENTS §5），不可用。

### Wan2.1-T2V-1.3B 832×480×33 帧（单卡稳态 ~1.5 s/step，20 步均值 1.94 s/step 含 ramp）

- 有效算力 ≈ 52–67 TFLOPS（**MFU ~22–28%**）→ compute-bound 但有空间。
- 分解：注意力（SDPA@S=14040）8.9 ms/层 ×30 层 ×2 CFG ≈ **0.53 s/step ≈ 35%**；
  其余为 MLP/proj（matmul 面接近 roofline）+ 调度开销。
- VAE tiling：tiled=1 vs tiled=0 **完全同速同显存**（38.8s vs 38.8s @20 步）→ 该尺寸无杠杆。

## 3. 多卡并行：已解锁（new_group 插件，1.55x）

### 3.1 根因（hccl c10d 缺口，两处）

真卡分布式原语探针（`mars/tests/` 配套探针）结论：

| 分布式能力 | 裸 hcPyTorch | 加插件后 |
|---|---|---|
| world PG init（backend=nccl→hccl） | ✅（不加 device_id 时） | ✅ |
| `init_process_group(device_id=...)` 后 `new_group` | ❌ **SIGSEGV**（`_new_process_group_helper`） | ✅（插件剥离 device_id） |
| `init_device_mesh → split_group` | ❌ **SIGSEGV**（`distributed_c10d.py:6270`） | ✅（插件以 new_group 等价建模） |
| new_group / 子群 all_reduce / singleton 群 | ✅ | ✅ |
| all_to_all（Ulysses SP 依赖） | ✅ | ✅ |

两处崩溃均属 hcPyTorch c10d→hccl 层（ncclCommSplit / device_id 附着 communicator 语义），
**vllm-omni 的 USP 实现已证实绕法**：`vllm_omni/diffusion/distributed/parallel_state.py`
全程用 `torch.distributed.new_group(ranks)` 构建 Ulysses/Ring 子通信群，不触碰 device_mesh。

### 3.2 插件：`mars/plugins/mars_dist_groups.py`（零上游源码修改）

- `install()` 打两个补丁：① 包裹 `dist.init_process_group` 剥离 `device_id` kwarg
  （调用方已 `torch.cuda.set_device(LOCAL_RANK)`）；② 替换 `diffsynth.core.distributed.context.init_device_mesh`
  为 new_group 等价的 `(cfg, sequence)` 二维网格 `MarsShimMesh`（提供 `mesh[name].get_group()` /
  `size()` / `dist.get_process_group_ranks` 消费面 API）。
- new_group 为集合调用：所有 rank 按固定顺序（先 cfg strided 群、后 sequence contiguous 群）进入每次创建。

### 3.3 真卡加速结果（Wan2.1-T2V-1.3B，20 步 @ 2×Mars GPU）

| 模式 | 步时 | 相对单卡 | 峰值显存(rank0) |
|---|---|---|---|
| 单卡基线 | 1939 ms/step | 1.00x | 23.81 GB |
| **CFG 并行（2 卡）** | **1251 ms/step** | **1.55x** | 23.81 GB |
| Ulysses 序列并行（2 卡） | 1352 ms/step | 1.43x | 23.81 GB |

CFG 并行优于 SP（S=14k/H=12 下每层 all_to_all 通信开销略大）。运行时：
`torchrun --standalone --nproc_per_node=2 mars/tests/test_wan21_par.py`（默认 `PAR_MODE=cfg`）。

## 4. 长序列注意力 / flashinfer 支持面分析

对拍条件：S=14040, H=12, D=128, bf16（Wan2.1 DiT 实际形状），`mars/tests/test_long_attn.py`：

| 后端 | 延迟 | 算力 | 数值（vs SDPA） | 结论 |
|---|---|---|---|---|
| torch SDPA | 8.9 ms | 136 TFLOPS | 基线 | ✅ 生产路径 |
| flash-attention-mars 2.6.3 (FA2) | 8.9 ms | 136 TFLOPS | **maxdiff=0（位一致）** | ✅ 等价 SDPA |
| flash-attn-3-mars 3.0.0 (FA3) | 8.9 ms | 136 TFLOPS | **maxdiff=0（位一致）** | ✅ 等价 SDPA（进程间非确定，见 AGENTS §5） |
| flashinfer-mars 0.2.6 (`single_prefill_with_kv_cache`) | ❌ JIT 编译失败 | — | — | ❌ 不可用（见下） |

- **SDPA/FA2/FA3 三后端同源**：三者在此形状下位一致、同速，说明 Mars 栈已把 dense 注意力
  统一 lowered 至同一 SDK kernel；切换后端无性能增益（与小序列对拍结论一致）。
- **flashinfer-mars 失败根因**：JIT 通过 cu-bridge（cucc→htcc）编译 `prefill_utils.cuh`
  模板时 20 个编译错误（`invalid explicitly-specified argument for template parameter 'KTraits'`
  等，针对 htcore1000）→ 其 SM90 CUTLASS 模板化 prefill kernel 与 htcc 模板/编译能力不兼容；
  且其 API 面为 ragged/paged KV cache（LLM serving 形态），与 diffsynth dense `attention_forward`
  契约失配。**结论：不接入 diffsynth**。
- **sageattention-mars 2.0.1 / spargeattention-mars 2.0.1 深度评测**（详见
  `mars/reports/quant-attn-deep-eval.md`）：两者均条件可用（D=128，sparge 另需 NHD），
  但性能严重负加速——sageattn S=14040 195.2ms / 6.2 TFLOPS（0.05x，rel err ~1.3%），
  spargeattn 126.9ms / 9.5 TFLOPS（0.07x，随机张量 rel ~48%）；sage 接入真实 Wan2.1
  还需 dtype 回退（输出恒 fp16）+ GQA head 约束 wrapper。**结论：均不接入**。
- 长序列注意力仍有 57%→~90% 的潜在空间，需 SDK 侧 dense FA kernel 效率提升（当前
  htcore 原生量化/稀疏重写内核仅 2.6%–4% 峰值，非应用层可解）。

## 5. 已排除的"伪优化空间"（实测无效）

- dtype 切换（fp16/bf16）：无差异
- VAE tiling 开关（该尺寸）：无差异
- torch.compile / flex_attention：性能为负（AGENTS §5）
- 注意力后端切换（SDPA/FA2/FA3）：三后端位一致、同速；flashinfer 不可用

## 6. 复现

```bash
source mars/scripts/env.sh
python mars/tests/perf_micro.py            # roofline 微基准（matmul/SDPA/conv/带宽）
TEST_DTYPE=fp16 python mars/tests/test_sd15.py   # dtype 对照
TEST_TILED=0 python mars/tests/test_wan21.py     # VAE tiling 对照
python mars/tests/test_long_attn.py        # S=14040 后端对拍（需 FA3+flashinfer）
torchrun --standalone --nproc_per_node=2 mars/tests/test_wan21_par.py  # CFG/SP 并行（插件自动生效）
```