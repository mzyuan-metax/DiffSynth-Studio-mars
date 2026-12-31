[中文版](README_CN.md)

# DiffSynth-Studio-mars

## 1. Overview

DiffSynth-Studio is ModelScope's integrated diffusion-model inference/training
framework. Coverage:

1. 100+ models across images (Qwen-Image, Flux, SD/SDXL, HiDream, Z-Image,
   MiniMax-H3, ...), video (Wan2.x, LTX2, MAGI-2, Vidu S3, ...) and
   audio/music (ACE-Step, MiniMax-Music3, ...).
2. Built-in memory management (offload/disk/quantization) and LoRA.
3. Distributed training/inference (FSDP2 / sequence parallel / expert parallel).
4. Pluggable attention backends.

This repository ports it to the **Mars HTHPCC stack**:

1. **Zero source modification** (upstream is device-neutral pure PyTorch).
2. Dependency-stack alignment.
3. Verified end-to-end on real Mars GPU hardware.

> Upstream source: [modelscope/DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (Apache-2.0).
> Version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and tags.

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 2.2.5 | Zero-source-modification port; attention backend auto-detect chain; 2-GPU CFG/SP unlock plugin |

## 2. Features

**Supported**:
- Diffusion inference pipelines: t2i / t2v / i2v / audio (SD1.5, Wan2.1, ...)
- Pluggable attention backends with auto-detect chain:
  `customized_fa_kernel → FA4 → FA3 → FA2 → xformers → torch`
  (FA3 takes the FA4 niche via ctypes HCFLASH binding)
- Quantization: torchao INT8, entropack (eager fallback), bitsandbytes-mars
  NF4/FP4 (serialization round-trip maxdiff=0)
- Memory management: offload / disk offload / vram config
- Distributed: FSDP2 + Ulysses SP + CFG parallel (2-GPU: CFG 1.55x, SP 1.43x)
  via the `mars_dist_groups` plugin (zero upstream source change)
- LoRA load/merge, model weight conversion

**Not supported / known limitations** (AGENTS.md / mars/OPS.md):
- FP8 hardware-gated off (no FP8 MMA on this platform; FP8/FP4 paths and
  DeepGEMM fp8 unavailable — models run bf16)
- entropack GPU codec (cupy RawKernel) unavailable → eager fallback
- torchao int4_w4a16 unavailable (mslk>=1.0 not publicly released) → 4-bit via
  bitsandbytes-mars
- torch.compile/flex: correct but performance-negative (~200x/~3000x slower) —
  verified, disabled by default (production SDPA/FA2/FA3)
- FA3 cross-process nondeterminism (±1/255 mean drift) — use
  `DIFFSYNTH_ATTENTION_IMPLEMENTATION=flash_attention_2` for reproducible output

## 3. Functionality

Core capabilities: diffusion inference pipelines (t2i / t2v / i2v / audio),
LoRA load & merge, weight conversion, quantized loading, memory offload,
distributed parallelism (FSDP2/Ulysses/EP); training runner scripts present,
real-card training verification pending.

**Test coverage** (five-category coverage, test what exists; lists in
`mars/reports/`, code in `mars/tests/`, one-click
`bash mars/tests/run_all.sh` → 13/13 PASS):

| Category | Status | Coverage |
|---|---|---|
| Operators | covered (attention backends / Triton kernels / quant matmul / parallel comm) | **12/17 = 71%** (ops-coverage.md) |
| Function API | covered (pipeline / ModelConfig / quant config / attention registry / distributed) | **8/10 = 80%** (api-coverage.md) |
| CLI flags | n/a (no CLI entry upstream; example scripts count under function API) | — |
| Service API | n/a (not a service) | — |
| Web UI | n/a (WebUI is a separate upstream repo) | — |

## 4. Prompt

```text
Port DiffSynth-Studio to Mars HTHPCC.
Setup: conda-py312 + offline wheel stack (--no-index --find-links).
Verify: bash mars/tests/run_all.sh  (13 checks incl. 2-GPU CFG/SP)
```

Full prompt and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

Pure-Python install, no compilation:

```bash
pip install --no-index --no-deps .   # after the offline Mars wheel stack
```

Details: [mars/QUICK_START.md](mars/QUICK_START.md) + AGENTS.md.

## 6. Verify

```bash
bash mars/tests/run_all.sh
```

13 checks (SD1.5 t2i smoke, Wan2.1 t2v, FA2-vs-SDPA parity, hcTriton kernels,
torchao INT8, entropack eager, bitsandbytes NF4/FP4, inductor/flex, long-seq
parity, quant-attn deep eval, roofline micro, 2-GPU CFG, 2-GPU SP).

## 7. Run (Demo)

```bash
source mars/scripts/env.sh
python examples/wan2.1/t2v_1.3B.py   # or SD1.5 t2i examples; models under
                                      # $DIFFSYNTH_MODEL_BASE_PATH
```

## 8. Requirements

- Hardware: Mars GPU (1 for single-GPU checks; 2 for CFG/SP checks)
- Software floor: HTHPCC SDK ≥ 3.10.2.6; driver ready; Python ≥ 3.10
  (verified 3.12)
- Key dependencies:

| Dependency | Version | Notes |
|---|---|---|
| torch (hcPyTorch) | 2.13+mars | torch.cuda native compat |
| hcTriton | 3.6 | kernels |
| flash-attention-mars | 2.6.3 | FA2 path |
| flash-attn-3-mars | v3.1.0 | HCFLASH native kernels (auto-priority over FA2) |

Dependency single source of truth: [mars/requirements.txt](mars/requirements.txt).

## 9. Release

- Tag `v2.2.5` + GitHub Release; Releases page:
  https://github.com/mzyuan-metax/DiffSynth-Studio-mars/releases
- License: Apache-2.0 (upstream DiffSynth-Studio).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
