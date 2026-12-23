# 算子覆盖清单（ops-coverage）

> 五类覆盖之「算子」类。覆盖率 = 支持 /（支持 + 不支持）= **12 / 17 = 71%**（一键复现 `mars/scripts/run_all_tests.sh`：13/13 PASS）。
> 「支持」= 真卡验证通过（含功能正确但性能为负、默认不启用者，附注说明）；
> 「不支持」逐条给出原因（硬件门控 / 编译器缺口 / 上游未实现 / 有意裁剪）。
> 逐项实测数据与方法：AGENTS.md §6；测试代码：`mars/tests/`。

## 支持（10）

| # | 算子/路径 | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | torch SDPA（bf16/fp16） | 缺省注意力后端兜底；管线主路径 | SD1.5/Wan2.1 冒烟通过 |
| 2 | FlashAttention-2（flash-attention-mars） | 与 SDPA **位一致**（6 组 B/H/S/D × dtype，maxdiff=0），速度相当（0.92–1.01x） | `test_attn_compare.py` |
| 3 | FlashAttention-3（flash-attn-3-mars） | 装上后自动优先级高于 FA2；SD15 冒烟通过（~200 ms/step 与 FA2 相当）；**进程间非确定**（同 seed 均值漂移 ±1/255，扩散混沌放大 bf16 舍入），复现场景用 FA2/SDPA | `test_sd15.py`（强制 env） |
| 4 | flex_attention | 数值正确（causal maxdiff 3.9e-3 / full 1.95e-3，bf16 容差级）；**性能为负**（causal 183ms vs SDPA 0.06ms，~3000x）→ 验证通过、默认不启用 | `test_inductor_flex.py` |
| 5 | torch.compile（inductor 代码生成） | 与 eager **位一致**（maxdiff=0）；小层性能为负（4.1ms vs 0.02ms）→ 验证通过、默认不启用 | `test_inductor_flex.py` |
| 6 | 上游 Triton kernel：vidu_s3 RoPE（build_phases + rotate） | hcTriton 编译 + split-half 语义参考对拍 maxdiff=7.8e-3（bf16 舍入级） | `test_triton_kernels.py` |
| 7 | 上游 Triton kernel：magi2 sigmoid_affine（wrap_triton） | hcTriton 编译 + 参考对拍 maxdiff=0 | `test_triton_kernels.py` |
| 8 | torchao INT8 量化 matmul（w8a16 / w8a8） | 量化往返 + 前向精度 rel err ~1e-2 | `test_torchao.py` |
| 9 | entropack INT8/lossy 量化（eager 回退） | 功能完整（cupy GPU 编解码不可用→eager）；dynamic 前向小层 ~7.6x 减速 | `test_entropack.py` |
| 10 | bitsandbytes API NF4/FP4 量化 matmul | 经 API 兼容变体验证：量化/前向/序列化契约往返 maxdiff=0；packed uint8 [N,K/2]（4x 显存缩减） | `test_bnb_integration.py` |
| 11 | 多卡 CFG 并行 / Ulysses SP 通信（all_reduce/all_to_all） | 经 `mars/plugins/mars_dist_groups.py` 解锁 hccl 子群缺口；Wan2.1 2 卡 CFG 1251 ms/step（1.55x）、SP 1352 ms/step（1.43x） | `test_wan21_par.py` |
| 12 | S=14040 长序列 dense 注意力（SDPA/FA2/FA3 对拍） | 三后端 8.9ms/136 TFLOPS 位一致；flashinfer JIT 失败、sage/sparge 负加速（0.05x/0.07x）归档 | `test_long_attn.py` / `test_quant_attn_deep.py` |

## 不支持（5）

| # | 算子/路径 | 原因 |
|---|---|---|
| 1 | FP8 matmul（`torch._scaled_mm` fp8、DeepGEMM fp8/fp4） | **硬件门控**：本平台无 FP8 MMA；相关模型走 bf16 |
| 2 | SageAttention 内核（head_dim≠128 模型，如 SD1.5 D=64） | **上游内核硬约束**：head_dim=128 绑定（否则未捕获 ValueError）；条件可接（D=128 + 显式 env + 回退 wrapper，配方见 `attention-backends.md`） |
| 3 | FlashAttention-4（`flash_attn.cute`） | **编译器/生态缺口**：CuTe DSL JIT 依赖 NVIDIA 工具链（PTX/ptxas），与 htcc 执行模型不兼容；等价能力由 FA3 覆盖 |
| 4 | entropack GPU 编解码（cupy RawKernel） | **生态缺口**：cupy 无本平台替代；eager 回退保功能、性能受限 |
| 5 | bitsandbytes 原生融合 4-bit GEMM | **编译器缺口**：上游内核 32-lane warp shuffle 假设与本栈 64-lane warp 不兼容；以 dequant→bf16 matmul 替代（本平台无 4-bit tensor core，替代路径为性能上界） |
| 6 | flashinfer-mars dense prefill JIT kernel | **编译器缺口**：`prefill_utils.cuh` KTraits 模板经 cu-bridge/htcc 编译 20 错（htcore1000） |
| 7 | sageattention-mars / spargeattention-mars 量化注意力接入 | **性能否决**（非功能不支持）：功能可用但 0.05x/0.07x 严重负加速（见 `quant-attn-deep-eval.md`） |