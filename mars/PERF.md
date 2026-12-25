# PERF — DiffSynth-Studio-mars 性能台账（2026-12-25 优化轮 #2）

> 方法：`mars/tests/perf_micro.py`（roofline 微基准，torch-Event 计时）+ 管线冒烟步时。
> 真机：Mars GPU（GPU1 pin，omni030-venv，DiffSynth 2.2.5 栈）。
> roofline 峰值参照：bf16 matmul 240 TFLOPS / 带宽 1465 GB/s（台账基线）。

## roofline 微基准（2026-12-25 复跑）

| 项 | 结果 | 效率 |
|---|---|---|
| matmul 8192×8192 bf16 | 4.91 ms = **224.1 TFLOPS** | 93% @ peak 240 |
| SDPA @ Wan2.1 形状 (1,12,14040,128) bf16 | 8.9 ms = **135.7 TFLOPS** | 57% @ peak 240 |
| conv 2×320×64×64 k3 s1 | 0.17 ms = 87.6 TFLOPS | 36% @ peak 240 |
| 带宽 2GB bf16 reduce | 1.42 ms = **1406 GB/s** | 96% @ 基线 1465 |

注意力-only 步时下界（Wan2.1-1.3B，30 层 ×2 CFG）：0.54 s/step。

## 管线步时与后端对比（既有实证汇总）

| 项 | 结果 | 来源 |
|---|---|---|
| SD1.5 t2i 512² bf16 单卡 | 175 ms/step（50 步 8.8s，峰值 2.50GB） | 管线冒烟 |
| Wan2.1-T2V-1.3B t2v 832×480 tiled 33 帧 | 1.5 s/step（峰值 23.81GB） | 管线冒烟 |
| FA2 vs SDPA | **位一致**（maxdiff=0），速度相当（0.92–1.01x） | test_attn_compare |
| FA3（flash-attn-3-mars v3.1.0） | fp16 D128 峰值 ~145 TFLOPS；**进程间非确定 ±1/255** | attention-backends 报告 |
| 长序列 S=14040 三后端 | SDPA/FA2/FA3 8.9ms/136 TFLOPS 位一致 | test_long_attn |
| 2 卡 CFG 并行 / Ulysses SP | 1251 ms/step（1.55x）/ 1352 ms/step（1.43x） | test_wan21_par |

## 优化结论（生产路径定界）

1. **生产注意力路径 = SDPA/FA2**（位一致、可复现）；FA3 仅性能探索（非确定）。
2. **torch.compile / flex_attention 默认不启用**：正确性过但小层 ~200x / causal ~3000x 负加速。
3. **量化/稀疏注意力不接入**：flashinfer JIT 失败、sage/sparge 0.05x/0.07x 负加速（归档）。
4. **多卡扩展**：CFG 1.55x / SP 1.43x（mars_dist_groups 插件）；轻负载 TP 回退单卡层式 offload。
5. 长序列 dense FA 效率 57%→~90% 需 SDK 侧 htcore 优化（待移植项）。

## 复现命令

```bash
CUDA_VISIBLE_DEVICES=1 python mars/tests/perf_micro.py   # roofline 微基准
bash mars/tests/run_all.sh                                # 13 功能门禁（含管线冒烟）
```
