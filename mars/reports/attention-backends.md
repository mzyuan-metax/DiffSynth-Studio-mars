# DiffSynth-Studio × Mars HTHPCC 注意力后端集成方案

> 调研对象：DiffSynth-Studio v2.2.5（上游 commit 7731c85，工作副本
> `DiffSynth-Studio-mars/`，零源码修改形态）的可插拔注意力注册表
> （`diffsynth/core/attention/`），目标：把 Mars HTHPCC 栈的注意力移植包
> 接入该注册表。本文档为只读调研产物，未改动上游仓库任何文件。
>
> 日期：2026-12-23 ｜ 基线环境：hcPyTorch 2.13.0+mars3.10.2.6（cp312）、
> flash-attention-mars 2.6.3（已装、已验证）、Mars GPU 真卡。

---

## (a) 注册表 API 契约

### a.1 注册函数精确签名

`diffsynth/core/attention/registry.py`：

```python
@dataclass(frozen=True)
class AttentionBackend:
    func: Callable
    supports_causal: bool = False
    supports_window: bool = False
    supports_mask: bool = False
    supports_gqa: bool = False

def register_attention_implementation(
    name: str,
    func: Optional[Callable] = None,
    supports_causal: bool = False,
    supports_window: bool = False,
    supports_mask: bool = False,
    supports_gqa: bool = False,
): ...
```

语义要点：

- `name` 经 `strip().lower()` 后作为字典键存入模块级 `_ATTENTION_BACKENDS`；
  重复注册同名即覆盖（后注册者胜）。
- 注册是**导入时副作用**：各后端模块（如 `flash_attention.py`）在 import 时
  按「依赖包是否可 import」条件注册。自定义后端必须在**第一次
  `attention_forward` 调用之前**完成注册（典型做法：在入口脚本顶部
  `import my_backend_module`）。
- `get_attention_implementation(name)` 未命中时抛 `ValueError`，错误信息里
  列出当前已注册名，并提示检查 `DIFFSYNTH_ATTENTION_IMPLEMENTATION`。
- `list_attention_implementations()` 返回排序后的已注册名列表。

### a.2 func 的调用契约

`local_attention_forward`（`attention.py`）最终以下列形式调用后端函数
（第 64–71 行）：

```python
kwargs = {"scale": scale}
if backend.supports_causal:  kwargs["is_causal"] = is_causal
if backend.supports_mask:    kwargs["attn_mask"] = attn_mask
if backend.supports_window:  kwargs["window_size"] = window_size
return backend.func(q, k, v, q_pattern, k_pattern, v_pattern, out_pattern, dims, **kwargs)
```

即 func 的契约签名：

```python
def my_func(q, k, v,
            q_pattern="b n s d", k_pattern="b n s d", v_pattern="b n s d",
            out_pattern="b n s d", dims=None,
            scale=None,                      # 总是传入
            is_causal=False,                 # 仅 supports_causal=True 时传入
            attn_mask=None,                  # 仅 supports_mask=True 时传入
            window_size=None):               # 仅 supports_window=True 时传入
```

- **位置参数前 9 个固定**：q、k、v 张量 + 四个 layout pattern 字符串 +
  `dims`（einops 命名维度字典，供 rearrange 使用；`None` 视为 `{}`）。
- **关键字参数只传声明支持的那些**（`scale` 无条件传）。未声明支持的特性
  （causal/mask/window）由 `local_attention_forward` **逐调用回退**到
  `torch_sdpa` / `torch_sdpa_sliding_window`（结果仍正确，只是走 SDPA）。
- **layout pattern**：形如 `"b n s d"` 的空格分隔字符串，`s` 轴为 token 轴
  （cu_seqlens 分段逻辑靠 `pattern.split().index("s")` 定位）。模型侧常见
  `"b n s d"`（head 在前）与 `"b s n d"`（head 在后，Wan/Flux DiT 风格）。
- **返回约定**：返回**单个张量**，layout 为 `out_pattern`。内置后端普遍先
  用 `rearrange_qkv(...)` 归一到自己内核要求的输入 layout（FA 系/xformers
  用 `"b s n d"`；sage/torch/flex 用 `"b n s d"`），算完再
  `rearrange_out(...)` 回到 `out_pattern`。自定义后端应照此办理
  （直接复用 `common.py` 的 `rearrange_qkv` / `rearrange_out`）。
- **`supports_gqa` 目前为预留位**：不影响路由（官方文档明确「reserved for
  future use」）。GQA 实际可用性取决于 func 本身——diffsynth 对 GQA 的处理
  是：head 数不匹配时内置后端自行处理（torch_sdpa 用 `enable_gqa` 或
  repeat 展开；sage/sparge 内核原生支持 Hq%Hkv==0）。
- **cu_seqlens（packed/变长）**：在注册表之外处理——按段 narrow 后递归调用
  `local_attention_forward`，后端 func 只看到连续段，无需感知 cu_seqlens。
- **flex 旁路**：`use_flex=True` 或 `score_mod is not None` 时**绕过注册表**
  直接走 `flex_attention()`（`torch.compile(torch flex)`）；
  `compatibility_mode=True` 时直接走 `torch_sdpa`。这两条路径与注册表后端
  无关（见 §(e) flex 风险）。

### a.3 环境选择逻辑与缺省优先级

`initialize_attention_priority()`（import `diffsynth.core.attention.attention`
时执行一次，结果固化到模块常量 `ATTENTION_IMPLEMENTATION`，**运行期改环境变量
无效**）：

1. 若设置了 `DIFFSYNTH_ATTENTION_IMPLEMENTATION`：直接取其值
   （`strip().lower()`），**不做存在性校验**——名字未注册时到第一次
   attention 调用才抛 `ValueError`。
2. 否则按固定优先级选第一个**已注册**（依赖可 import）的实现：
   `customized_fa_kernel → flash_attention_4 → flash_attention_3 →
   flash_attention_2 → xformers`，全都不在则 `"torch"`。
   注意：**`sage_attention` 不在自动优先级内**（上游因其反向误差大，
   只允许显式 env 指定，训练也不推荐）。

Mars 现状：flash-attention-mars 已装 → 自动选中 `flash_attention_2`（已实测）。
FA4 探测 `flash_attn.cute` 失败自动跳过；FA3 装 flash-attn-3-mars 后会自动
升到 `flash_attention_3`（优先级高于 FA2）。

### a.4 最小自定义后端示例

在 Mars 环境给 FA3（HCFLASH 原生内核）或任意自研内核挂一个独立注册名，
**不改上游仓库**（放进你自己的脚本目录，入口脚本先 import 它）：

```python
# my_attn_backend.py —— 用法：先 import 本模块，再
# export DIFFSYNTH_ATTENTION_IMPLEMENTATION=my_attn
import torch
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.core.attention.common import rearrange_qkv, rearrange_out

def my_attn_func(q, k, v,
                 q_pattern="b n s d", k_pattern="b n s d", v_pattern="b n s d",
                 out_pattern="b n s d", dims=None,
                 scale=None, is_causal=False, window_size=None):
    # 归一到内核要求的 "b s n d"（以 FA 系内核为例）
    q, k, v = rearrange_qkv(q, k, v, q_pattern, k_pattern, v_pattern,
                            "b s n d", dims)
    ws = (window_size, window_size) if window_size is not None else (-1, -1)
    from flash_attn_3 import flash_attn_interface          # flash-attn-3-mars
    out = flash_attn_interface.flash_attn_func(
        q, k, v, softmax_scale=scale, causal=is_causal, window_size=ws)
    if isinstance(out, tuple):                              # 部分入口返回 (out, lse)
        out = out[0]
    return rearrange_out(out, out_pattern, "b s n d", dims)

register_attention_implementation(
    "my_attn", my_attn_func,
    supports_causal=True,      # 声明后才会有 is_causal kwarg 传入
    supports_window=True,
    supports_mask=False,
    supports_gqa=True,         # 预留位，如实申报
)
```

验证注册生效：

```python
from diffsynth.core.attention import list_attention_implementations
print(list_attention_implementations())   # 应含 'my_attn'
```

---

## (b) 逐后端集成配方

### b.1 flash-attn-3-mars（`flash_attention_3`）——★ 首选，零代码点亮

- **diffsynth 侧点亮条件**：`pip install` flash-attn-3-mars wheel 后，
  `diffsynth/core/attention/flash_attention.py` 的
  `from flash_attn_3 import flash_attn_interface` 成功 →
  `FLASH_ATTN_3_AVAILABLE=True` → 自动注册 `flash_attention_3`，
  且**自动优先级高于 FA2**（无需 env）。也可显式
  `DIFFSYNTH_ATTENTION_IMPLEMENTATION=flash_attention_3`。
- **包形态**：纯 Python `py3-none-any` wheel；v3.1.0 含 `flash_attn_3` 包 +
  顶层 `flash_attn_interface` 兼容模块（re-export 6 函数）。
- **内核路线**：v3.1.0 为 **HCFLASH 原生内核**（ctypes 绑定 SDK 的
  `libhcFlashAttn.so`，package `hcflashattn`，可用 `HCFLASH_LIB` 覆盖路径）；
  v3.0.0 为纯 Python 路由到 FA2 三入口（fwd/varlen_fwd/fwd_kvcache）。
  **推荐直接上 v3.1.0**（原生 kernel 实测 fp16 D128 峰值 ~145 TFLOPS，
  且实装 backward——超集能力）。
- **数值预期**：与 FA2/SDPA **非位一致**（独立内核实现）：fp16 D64/128
  max|diff| 2.4e-4~1.1e-3，bf16 7.7e-3~9.0e-3（causal）；varlen fp16 ~9e-4。
  管线级输出应语义一致、帧间统计接近。
- **风险点**：
  - head_dim 门控：fwd ≤512 且为 8 的倍数（内部 round 32）；**fp32 不支持**
    （扩散模型 bf16/fp16 路径无碍）；
  - fp8 输入全架构报错（`only htcore1600 series support fp8 attention`，
    与平台 fp8 硬件缺口一致）；
  - 依赖 SDK 内 `libhcFlashAttn.so` 存在（`hcflash_available()` 可探针）；
  - `minimax_h3_dit_vdn` 等直连 `flash_attn.cute` 的路径不受影响（见 §(d)）。
- **工作量**：**≈0**（装 wheel 即可）。验证半天。

### b.2 sageattention-mars（`sage_attention`）——条件可用，仅显式 env

- **diffsynth 侧点亮条件**：装 sageattention-mars wheel →
  `from sageattention import sageattn` 成功 → 自动注册 `sage_attention`，
  但**不在自动优先级内**，必须
  `DIFFSYNTH_ATTENTION_IMPLEMENTATION=sage_attention`（import diffsynth 前设置）。
  注册的能力位全 False（无 causal/mask/window 声明）→ 带 causal/mask/window
  的调用自动回退 SDPA；GQA 由内核原生支持（Hq%Hkv==0）。
- **包 API**：`sageattn(q, k, v, tensor_layout="HND"|"NHD", is_causal=False,
  sm_scale=None, smooth_k=True, return_lse=False)`；另有 `sageattn_varlen`、
  `sageattn_fp8`。diffsynth 包装只传 `sm_scale`，layout 默认 HND 与
  `"b n s d"` 匹配。
- **内核路线**：hcTriton 量化器（per-block INT8 QK / e4m3）+ htcore 原生
  重写内核（hctlass cute 底座；INT8 走 FP16-MMA + FP32 累加的精确整数收缩，
  零新硬件依赖）。上游 SM80 手写 PTX 内核架构性不兼容，未采用。
- **数值预期**：量化注意力，**非位一致**；vs 修复后语义参考 out maxerr
  ≤1.15e-3（fp16/bf16、causal、GQA、odd seqlen 全网格 PASS，门 5e-3）。
  管线级应语义一致；量化噪声随 seqlen 变化。
- **风险点（重要）**：
  - **head_dim 必须 = 128**，否则 `ValueError("htcore SageAttention requires
    head_dim=128")`——且该异常**不会被 diffsynth 捕获回退**，会直接打断
    推理。SD1.5 UNet 等 D=64 模型**不可用**；Wan/Flux 系 DiT（D=128）可用。
    建议接入前在 wrapper 层加 D!=128 的 SDPA 回退保护（自定义注册名实现）。
  - **输出 dtype 恒 fp16**（FP16-PV 路径，bf16 输入亦然，无回转）——下游
    若有 dtype 敏感断言需注意（diffsynth 管线一般容忍 promotion，实测确认）。
  - FP8-PV 路径仅 htcore1600 系；当前平台自动走 INT8-QK+FP16-PV。
  - 训练场景上游明确不推荐（反向误差大）；本调研仅覆盖推理。
- **工作量**：点亮 ≈0（env）；**稳妥接入建议写 10 行 wrapper**（D!=128 或
  异常时回退 SDPA，注册为 `sage_attention_safe`），半天含真卡对拍。
- **附注**：`diffsynth/utils/custom_ops/sage_attention_8bit.py`（Vidu-S3 文档
  提到的 8-bit 自定义 op）要求 `sageattn_qk_int8_pv_fp8_cuda(_sm90)` 绑定且按
  SM capability 门控（9.0/8.9/12.x）——**Mars sage wheel 不导出这两个符号**，
  该 op 在 Mars 上自动回退 SDPA（警告后 fallback），属预期行为，无需处理。

### b.3 xformers-mars（`xformers`）——可点亮，价值低

- **diffsynth 侧点亮条件**：装 xformers-mars wheel → `import xformers.ops`
  成功 → 自动注册 `xformers`（能力位全 False）。自动优先级里排在 FA2 之后
  （第 5 位），Mars 装了 FA2 就轮不到；需显式
  `DIFFSYNTH_ATTENTION_IMPLEMENTATION=xformers` 才生效。
- **内核路线**：native 仅纯 CPU C++（`XFORMERS_MARS_CPU_ONLY=1` 构建，
  13 个 .cpp）；**GPU attention 经 `xformers.ops.fmha.flash` 委派 flash_attn**
  （需 flash_attn ≥2.6，Mars 已有 2.6.3）；Triton 核走 hcTriton。
  cutlass/CUDA 手写核为诚实缺口（参照 wheel 蓝图本身也不含）。
- **数值预期**：委派 FA2 → 与 FA2 路径数值一致（即与 SDPA 位一致的既有结论
  同样成立）。
- **风险点**：委派链的 op 选择/入参适配（`memory_efficient_attention(q,k,v,
  scale=...)`，`"b s n d"` layout）需真卡确认；CPU-only native 面若被意外
  路由到 GPU 会报错（应只走 flash 委派）。
- **工作量**：装 wheel + env ≈0；验证半天。主要价值是**委派链健全性检查**，
  性能上无增益（最终仍落 FA2/同一 SDK 路径）。

### b.4 flashinfer-mars —— 不适用（无接入点）

- diffsynth 全仓**无任何 flashinfer 调用点**（grep 零命中）；FlashInfer 的
  attention API 是 LLM serving 形态（paged KV cache、BatchDecode/Prefill
  wrapper、scheduler metadata），与 diffsynth 的 dense
  `attention_forward(q,k,v,...)` 契约不匹配，写 wrapper 属于造桥而非点亮。
- 且其 attention 主路径本身就是 **fa2 后端**（无 sm90/fa3 路径）——即便硬接，
  数值/性能上限就是 FA2，无增量价值。
- **结论：不接入**。若未来出现 flashinfer 依赖的管线（如某些 LLM 前端），
  再按 `flashinfer-python` API 评估。

### b.5 spargeattention-mars —— 需自定义 wrapper，条件可用

- **diffsynth 侧点亮条件**：**无现成调用点**（注册表无 sparge 后端）。
  需自写 wrapper：`from spargeattention import spargeattn` → 按 §(a.4) 模式
  注册（如 `sparge_attention`，`supports_causal=True`——spargeattn 原生支持
  is_causal/sm_scale，bottom-right 对齐语义）→
  `DIFFSYNTH_ATTENTION_IMPLEMENTATION=sparge_attention`。
- **包 API**：`spargeattn(q, k, v, topk=0.8, simthreshd1=-0.1, pvthreshd=25,
  attention_sink=False, tensor_layout="HND"|"NHD", is_causal=False,
  sm_scale=None, return_lse=False)`。
- **内核路线**：hcTriton 融合量化器（厂商代码逐行保留：块均值池化 + 行 L2 +
  余弦 Gram + per-block INT8 量化）+ htcore 原生重写内核；块选择
  top-(topk·nk) ∪ 低相似块 ∪ causal ∪ sink。
- **数值预期**：**块稀疏近似注意力**（topk=0.8 默认丢 ~20% 块）——与
  dense SDPA/FA2 的差异是**结构性的**（非纯舍入噪声），对拍判据应放宽为
  「语义一致 + 余弦相似度/统计量接近」，而非位一致或 ≤1e-3。
- **风险点**：
  - head_dim：64<D<128 内部 pad 到 128；**D≤64 绑定层 RuntimeError**
    （`Unsupported head_dim`）——同 b.2 需要 wrapper 回退保护；
  - **输出 dtype 恒 fp16**（bf16 输入 → V 转 fp16 → 输出 fp16 不回转）；
  - 原生 `.so` 仅 Arch1000 符号（htcore1500/1600 行为为自有实现口径）；
  - 参照内核的 causal 语义有已知缺陷（Q 块首行界/对角丢弃），本包按
    FA2 公式修正——与上游参照对拍时会出现「有意偏离」。
- **工作量**：wrapper + 回退保护 ~0.5 天；真卡管线级验证 1 天。优先级最低
  （扩散管线对块稀疏近似的收益/风险比未证实）。

---

## (c) Wheel 清单表（GitHub Release 实测，2026-12-23 查询）

| 仓库 | release tag | 附件 wheel | import 名（关键 API） |
|---|---|---|---|
| sageattention-mars | v2.0.1 | `sageattention-2.0.1+sageattention2.0.1.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl` | `sageattention`（`sageattn` / `sageattn_varlen` / `sageattn_fp8`） |
| xformers-mars | v0.0.22 | `xformers-0.0.22+xformers0.0.22.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl` | `xformers`（`xformers.ops.memory_efficient_attention`） |
| flash-attn-3-mars | **v3.1.0**（另有 v3.0.0、v3.0.0-hcflash） | `flash_attn_3-3.1.0+mars3.10.2.6torch2.13-py3-none-any.whl` | `flash_attn_3`（`flash_attn_interface` 6 函数；顶层 `flash_attn_interface` 兼容模块） |
| flashinfer-mars | v0.2.6 | `flashinfer-0.2.6+flashinfer0.2.6.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl` | `flashinfer`（本方案不接入） |
| spargeattn-mars | v2.0.1 | `spargeattention-2.0.1+spargeattention2.0.1.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl` | `spargeattention`（`spargeattn`） |
| flash-attention-mars（参照，已装） | v2.6.3 | `flash_attn-2.6.3+torch2.13-cp312-cp312-linux_x86_64.whl`（+ 4 个 fa-subs 子包 wheel） | `flash_attn`（`flash_attn_func`） |

注：仓库 org 前缀按 `mars-hpcc-github` 技能发布规范（文中依红线不展开）。
`spargeattention-mars` 拼写的仓库不存在（404），实际仓库名为
`spargeattn-mars`。

---

## (d) FA4（`flash_attn.cute`）评估结论：**不可接，有替代**

- **DiffSynth 侧事实**：`flash_attention.py` 探测
  `from flash_attn.cute import flash_attn_func`（FA4 的 CuTe DSL 接口，
  返回可能是 tuple，取 `out[0]`）；`minimax_h3_dit_vdn.py` 另直连
  `flash_attn.cute.interface.flash_attn_varlen_func`（该模型本身被 fp8
  硬件门控挡住，不影响结论）。
- **可行性判断：不可接**。理由：
  1. `flash_attn.cute` 是 NVIDIA CuTe DSL 的 **Python JIT 面**，编译流水线
     依赖 NVIDIA 工具链（DSL→MLIR→PTX→ptxas 产 SASS）；Mars GPU 不消费
     PTX，设备代码必须经 htcc/htcore 路线生成——执行模型层面不兼容
     （与上游手写 PTX MMA 内核在既有移植中「架构性不兼容」的结论同族）。
  2. 本地实证：flash-attention-mars 2.6.3 wheel 内**无 `cute` 子模块**
     （zipfile 枚举确认，仅 `flash_attn` 包 + `flash_attn_2_cuda` 扩展）→
     FA4 探测恒失败，自动优先级自动跳过（与仓库 AGENTS.md 实测一致）。
  3. SDK 侧的 cute 面（hctlass 模板）是 C++ 编译期底座、且 Python cute 面
     为 assert 桩（xformers 移植先例），不存在可 JIT 的 Python CuTe DSL
     等价物。
- **替代方案**：FA4 在 DiffSynth 注册表里的能力位是
  causal+window+gqa、`"b s n d"` 布局、tuple-or-tensor 返回——
  **flash-attn-3-mars v3.1.0（HCFLASH 原生内核）完整覆盖同一能力面**
  （fwd/causal/window/head_dim≤512、GQA、varlen、且多一个 backward），
  且自动优先级恰好排在 FA4 之后、FA2 之前——装上即无缝顶替 FA4 的生态位，
  零代码。无需也不应试图伪造 `flash_attn.cute` 模块。

---

## (e) 推荐接入顺序与真卡验证方法

> 前提纪律（AGENTS.md）：真卡测试遵守「部署→占用→测试→释放」闭环，
> `ht-smi` 确认空闲再跑、跑完按 PID 释放；对拍脚本可复用/扩展
> `scripts/test_attn_compare.py` 的网格（B/H/S/D × bf16/fp16 × causal）。

| 顺序 | 后端 | 动作 | 点亮方式 | 工作量 |
|---|---|---|---|---|
| 1 | flash-attn-3-mars v3.1.0 | 装 wheel，自动接管缺省后端 | 自动（优先级高于 FA2） | ~0 + 验证 0.5 天 |
| 2 | sageattention-mars | env 显式指定；建议先加 D=128 回退 wrapper | `DIFFSYNTH_ATTENTION_IMPLEMENTATION=sage_attention` | 0.5~1 天 |
| 3 | xformers-mars | env 显式指定，验证委派链 | `...=xformers` | 0.5 天 |
| 4 | spargeattn-mars | 自写 wrapper + 回退保护 | `...=sparge_attention` | 1~1.5 天 |
| — | flashinfer-mars | 不接入（无调用点、API 失配、上限=FA2） | — | — |
| — | FA4 | 不可接；由 FA3 顶替生态位 | — | — |

各后端真卡验证建议（对拍对象与判据）：

1. **算子级对拍**（扩展 `test_attn_compare.py`）：同一随机 q/k/v
   （B∈{1,2}、H∈{8,40}、S∈{512,1024,2048}、D∈{64,128}、bf16/fp16、
   causal 开/关），基准 = `torch_sdpa`（必要时加 fp32 SDPA 参考）：
   - FA3：判据 fp16 ≤5e-3、bf16 ≤2e-2（独立内核，非位一致）；
     另测 head_dim 8 的倍数边界与 fp32 拒绝行为。
   - sage：**仅 D=128 网格**；判据 out ≤5e-3（与其仓内门一致）+ 确认输出
     dtype=fp16；补测 D=64 时 wrapper 回退是否生效（不抛异常）。
   - xformers：判据与 FA2 位一致（同一委派目标）；确认未触碰 CPU native 面。
   - sparge：判据放宽为语义级（cosine ≥0.999、均值/方差接近）+ D≤64 回退；
     topk 扫描（0.6/0.8/0.95）看误差-稀疏度曲线。
2. **管线级冒烟**（与既有 SD1.5 / Wan2.1 基线对照）：
   - SD1.5 t2i 512×512（`scripts/test_sd15.py`）：D=64 路径——FA3/xformers
     适用；sage/sparge 应走回退（验证回退不炸）。对照峰值显存与 step 时间
     （基线：50 步 8.8s、峰值 2.50GB）。
   - Wan2.1-T2V-1.3B t2v（`scripts/test_wan21.py`，注意
     `redirect_common_files=False`）：DiT D=128——sage/sparge 可真跑；
     对照基线（30 步 53.9s、峰值 23.81GB）与抽帧目检。
   - 输出图像/视频与 FA2 基线做 perceptual/逐帧统计对照（量化后端允许
     可见但非结构性的差异；出现语义崩坏即 FAIL）。
3. **回归门禁**：每次接入后跑 `list_attention_implementations()` 快照 +
   FA2 vs SDPA 位一致复测（确保新包安装未扰动既有路径——例如 FA3 装上后
   缺省后端会从 FA2 切到 FA3，属预期但需记录）。

---

## (f) 与既有 FA2/SDPA 结论的对照

既有已验证结论（仓库 AGENTS.md §6，2026-12-22）：FA2 vs torch SDPA 6 组
（B/H/S/D × bf16/fp16，S=512–2048）**maxdiff=0.00e+00（位一致）**、速度相当
（0.92–1.01x）——两后端在 Mars 上 lowered 至同一 SDK 路径。

对本方案的含义：

1. **位一致是 FA2/SDPA 双后端同源的产物，不是 DiffSynth 注册表层的性质**。
   新接入后端分三类：
   - **同源委派类**（xformers→FA2）：预期同样位一致，可作为「委派链未变形」
     的强判据；
   - **独立原生内核类**（FA3/HCFLASH、sage/sparge 的 htcore 重写内核）：
     预期**非位一致**，判据切换到各自仓内已验证的误差门（FA3：fp16 ~1e-3、
     bf16 ~9e-3；sage：≤5e-3；sparge：语义级）；
   - **量化近似类**（sage/sparge 的 INT8-QK）：差异含结构性量化噪声，管线级
     以目检 + 统计对照兜底。
2. **速度预期**：FA2 与 SDPA 相当说明瓶颈在共享 SDK 路径而非算法差异；
   FA3/HCFLASH 原生内核（D128 实测 ~145 TFLOPS）是唯一有明确提速证据的项，
   故排第一。sage/sparge 的 INT8 量化理论带宽收益在 64-lane/16x16x16 执行
   模型上未实证，接入后以真卡 bench 为准，不预设加速。
3. **缺省行为变化需公告**：装 flash-attn-3-mars 后缺省后端自动从
   `flash_attention_2` 变为 `flash_attention_3`（优先级序），输出将从
   「与 SDPA 位一致」变为「FA3 内核数值」——对需要复现旧基线的对照实验，
   显式设 `DIFFSYNTH_ATTENTION_IMPLEMENTATION=flash_attention_2` 锁定。

---

## 附：证据索引

- 注册表/调用契约：`DiffSynth-Studio-mars/diffsynth/core/attention/`
  （registry.py、attention.py、common.py、flash_attention.py、
  xformers_attention.py、sage_attention.py、torch_attention.py、
  flex_attention.py）；官方文档 `docs/en/API_Reference/core/attention.md`。
- 调用点 grep：sage 直接引用在 `models/wan_video_dit.py`（仅探测标志，
  本版未实际调用）与 `utils/custom_ops/sage_attention_8bit.py`（SM 门控
  回退 SDPA）；xformers 直接引用在 `models/sd_text_encoder.py`、
  `models/flux_lora_encoder.py`（`xformers_forward`）、
  `models/longcat_video_dit.py`（`enable_xformers` 参数）；flex 路径在
  `models/qwen_image_21_dit.py`（`use_flex_attention`）、
  `models/wan_animate_2_dit.py`（score_mod）、`models/magi2_kernels.py`
  （triton 块窗 + flex 回退）；FA3 直连 `flash_attn_interface.flash_attn_3_cuda`
  在 `models/magi2_preview_dit.py`（fa3 v3.1.0 顶层模块不导出该符号 →
  ImportError → `FA3_SINK_AVAILABLE=False` 优雅回退，无碍）；FA4 直连
  `flash_attn.cute.interface` 在 `models/minimax_h3_dit_vdn.py`（fp8 门控
  模型，本就不可用）。
- wheel 面取证：本地 wheel 解包（sageattention/spargeattention/flash_attn_3
  v3.1.0 源码树、flash_attn 2.6.3 无 cute 子模块确认）。
- 各移植仓 AGENTS.md：`sage-mars-work/`、`sparge-mars-work/`、
  `flash-attn-3-mars-work/`（v3.1.0：HCFLASH 后端、backward 超集、
  head_dim/fp8 门控、误差矩阵）。
- Release 查询：`gh_api.sh GET repos/<org>/<repo>/releases`（2026-12-23，
  5 仓全部有 release 附件 wheel；`spargeattention-mars` 404 → 实名
  `spargeattn-mars`）。