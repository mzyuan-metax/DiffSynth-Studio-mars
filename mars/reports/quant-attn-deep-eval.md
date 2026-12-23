# 量化注意力深度评测：flashinfer-mars / sageattention-mars / spargeattention-mars

> 日期：2026-12-23 ｜ 环境：Mars GPU 真卡（64GB），hcPyTorch 2.13.0+mars3.10.2.6，SDK 3.10.2.6。
> 方法：下载三个官方 release wheel 安装到独立验证 venv，微基准（精度 vs torch SDPA + 延迟/吞吐）
> 覆盖 D=64/128 × S=512/4096/14040，并在真实 DiffSynth 管线（Wan2.1）验证注册表接入。
> 复现：`mars/tests/test_quant_attn_deep.py`、`mars/tests/test_long_attn.py`、`mars/tests/test_sage_pipeline.py`。

## 1. 总览结论

| 包 | 版本 / wheel | 真卡可用 | 精度 | 性能 vs SDPA | 结论 |
|---|---|---|---|---|---|
| **flashinfer-mars** | 0.2.6 / `flashinfer-0.2.6+flashinfer0.2.6.hpcc3.10.2.6-...whl` | ❌ JIT 编译失败 | — | — | **不接入** |
| **sageattention-mars** | 2.0.1 / `sageattention-2.0.1+sageattention2.0.1.hpcc3.10.2.6-...whl` | ⚠️ 条件可用（D=128） | rel ~1.3%（INT8 量化噪声） | **0.05–0.14x（慢 7–20x）** | **不推荐接入** |
| **spargeattention-mars** | 2.0.1 / `spargeattention-2.0.1+spargeattention2.0.1.hpcc3.10.2.6-...whl` | ⚠️ 条件可用（D=128, NHD） | rel ~48–56%（随机张量；块稀疏近似） | **0.07–0.09x（慢 11–15x）** | **不推荐接入** |

**核心判断**：三者在当前 Mars 栈上均**无法提升 S=14040 长序列注意力性能**（SDPA/FA2/FA3
已达 136 TFLOPS / 8.9ms 位一致同源），且量化/稀疏版本反而慢 7–20 倍；
应用层不应切换注意力后端，长序列优化空间需 SDK 侧 htcore 原生 FA kernel 提升。

## 2. 逐包深评

### 2.1 flashinfer-mars 0.2.6

- 依赖：`tvm_ffi`（需 `apache-tvm-ffi 0.1.11+mars3.10.2.6`，安装后 import 成功）。
- API 面：`BatchPrefillWithPagedKVCacheWrapper` / `BatchPrefillWithRaggedKVCacheWrapper` /
  `single_prefill_with_kv_cache`——LLM serving 的 ragged/paged KV 形态。
- 真卡 dense 对拍（`single_prefill_with_kv_cache`，S=14040, H=12, D=128, bf16, NHD）：
  **JIT 编译失败**（cu-bridge `cucc→htcc` 编译 `prefill_utils.cuh`，20 个模板错误，
  `invalid explicitly-specified argument for template parameter 'KTraits'`，针对 htcore1000）。
  根因：其 SM90 CUTLASS 模板化 prefill kernel 与 htcc 模板/编译能力不兼容（见
  `mars-hpcc-flashinfer` 技能：AOT fatbin 路线本身也以 fa2 后端为 attention 主路径）。
- 契约失配：diffsynth `attention_forward` 是 dense `[B,H,S,D]`，无 paged KV cache .Session 抽象，
  硬接需改写管线，收益为负。

### 2.2 sageattention-mars 2.0.1

- 路线：hcTriton 量化器 + htcore 原生重写内核（FP16-MMA + FP32 累加精确整数收缩，
  INT8-QK / FP16-PV）。
- 实测（`sageattn(q,k,v,tensor_layout="HND")`，bf16 输入）：

| S | H | D | SDPA | sageattn | 加速比 | maxdiff | rel err | 输出 dtype |
|---|---|---|---|---|---|---|---|---|
| 512 | 8 | 64 | 0.0ms | ❌ ValueError `requires head_dim=128` | — | — | — | — |
| 512 | 12 | 128 | 0.1ms | 0.4ms | 0.13x | 1.27e-2 | 1.29e-2 | fp16 |
| 4096 | 12 | 128 | 0.8ms | 16.0ms | 0.05x | 3.97e-3 | 1.33e-2 | fp16 |
| **14040** | **12** | **128** | **8.9ms (136 TFLOPS)** | **195.2ms (6.2 TFLOPS)** | **0.05x** | **2.50e-3** | **1.34e-2** | **fp16** |

- 精度：INT8 量化噪声稳定在 ~1.3%（与 `mars-hpcc-sageattention` 技能判据 ≤5e-3 maxdiff
  在 S≥4096 吻合；S=512 小尺度 maxdiff 1.27e-2 略超但属量化噪声）。
- 性能：**核心否决项**。6.2 TFLOPS（峰值 2.6%）远低于 SDPA/FA2/FA3 的 136 TFLOPS；
  说明 htcore 原生 INT8-QK 内核在此长度区间未做分块/流水优化，量化器 + 内核低效。
- 真实管线接入（`mars/tests/test_sage_pipeline.py` 注册到 diffsynth 注册表跑 Wan2.1）暴露
  两个集成约束：① 输出恒 fp16 → bf16 管线需 `.to(in_dtype)` 回退；② `num_qo_heads %
  num_kv_heads == 0` 硬约束 → 非 GQA 层抛 ValueError。**需 ~10 行回退 wrapper 才能安全接入，
  且接入后性能显著劣化，无实用价值**。

### 2.3 spargeattention-mars 2.0.1

- 路线：hcTriton 融合量化器（均值池化/余弦相似度/top-cdf 块选择）+ htcore 原生内核；
  **NHD-only 断言**（`tensor_layout == "NHD"`，与 diffsynth BHSD 契约需 transpose）。
- 实测（`spargeattn(qn,kn,vn,tensor_layout="NHD")`）：

| S | H | D | SDPA | spargeattn | 加速比 | maxdiff | rel err |
|---|---|---|---|---|---|---|---|
| 512 | 8 | 64 | 0.0ms | ❌ `headdim must be 128` | — | — | — |
| 512 | 12 | 128 | 0.1ms | 0.6ms | 0.09x | 5.09e-1 | 5.61e-1 |
| 4096 | 12 | 128 | 0.8ms | 12.0ms | 0.07x | 1.28e-1 | 4.95e-1 |
| **14040** | **12** | **128** | **8.9ms (136 TFLOPS)** | **126.9ms (9.5 TFLOPS)** | **0.07x** | **7.34e-2** | **4.82e-1** |

- 精度：随机高斯张量上 top-cdf 块选择（topk=0.8）导致大误差（rel ~48–56%）——
  属块稀疏近似的结构性差异（真实扩散激活具有局部相关性，误差会低于随机张量，但需语义级对拍）。
- 性能：9.5 TFLOPS（峰值 4%），慢 14x；块选择 Triton pipeline + 稀疏内核开销远超 dense SDPA。
- 结论：双重否决（精度结构差异 + 严重负加速），不接入。

## 3. 与 mars-hpcc 算子支持面的关系

- **dense 注意力面已收敛**：SDPA / FA2 / FA3 在 Mars 上位一致、同速（136 TFLOPS @ S=14040），
  三者统一 lowered 至同一 SDK kernel；这是当前最优路径。
- **量化/稀疏注意力面处于"功能落地、性能未达标"阶段**：sageattention-mars / spargeattention-mars
  完成了 htcore 原生重写（功能可用、数值可解释），但内核效率仅 2.6%–4% 峰值；
  与 mars-hpcc-flashinfer 的 AOT fatbin 路线同属"上游 SM90 CUTLASS/PTX 不可直移、需 htcore
  原生重写"家族，重写后的性能仍需多代迭代。
- **硬件能力**：INT8 峰值 480 TOPS（2× BF16）、INT4 已支持，但量化注意力 kernel 未把
  INT8 算力转化为端到端收益；这不是硬件门控，是 kernel 实现效率问题。

## 4. 建议

1. **生产路径保持 SDPA / FA2（位一致可复现）或 FA3（性能相当但进程间非确定）**；
   不引入 sageattention / spargeattention / flashinfer。
2. **长序列优化主线**转向：① 已解锁的多卡 CFG/SP 并行（1.55x，见 mars/OPS.md §3）；
   ② 推动 SDK 侧 dense FA kernel 效率提升（57%→90% 的潜在空间）；③ INT8 W8A8 DiT
   真规模性能实测（matmul 面 480 TOPS 峰值尚未在真实 DiT 上验证）。
3. **跟踪项**：sageattention-mars / spargeattention-mars 后续内核性能迭代（若达到 ≥SDPA
   再重新评估）；当前调研结论归档于本报告，避免重复试错。
