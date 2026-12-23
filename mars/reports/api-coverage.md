# 函数 API 覆盖清单（api-coverage）

> 五类覆盖之「函数 API」类。覆盖率 = 支持 /（支持 + 不支持）= **8 / 10 = 80%**（一键复现 `mars/scripts/run_all_tests.sh`：13/13 PASS）。
> 「本期未覆盖」单列第三桶（范围裁剪，非不支持）：上游模型 zoo 其余管线、LoRA 工具链、
> 分布式、训练 runner——脚本在位、接口可用，真卡验证留待后续工作线。

## 支持（7，真卡验证）

| # | API | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | `StableDiffusionPipeline.from_pretrained` / `__call__` | t2i 全链路（bf16） | `test_sd15.py`：50 步 8.8s，目检语义正确 |
| 2 | `WanVideoPipeline.from_pretrained` / `__call__` | t2v 全链路（bf16 tiled）；离线需 `redirect_common_files=False` | `test_wan21.py`：30 步 53.9s，抽帧目检正确 |
| 3 | `ModelConfig`（model_id / origin_file_pattern / vram_config / offload_*） | 离线模型解析（`DIFFSYNTH_MODEL_BASE_PATH` + `DIFFSYNTH_SKIP_DOWNLOAD`） | 两管线加载路径实证 |
| 4 | `QuantizeConfig` + 24 个已注册量化方法 | torchao / entropack / bitsandbytes 后端懒加载 + 在线量化流 | `test_torchao.py` / `test_entropack.py` / `test_bnb_integration.py` |
| 5 | 量化序列化契约（flatten/unflatten + prequantized 加载） | `cfg.flatten_state_dict` → `prepare_for_prequantized_load` → `unflatten_state_dict` → `load_state_dict(assign=True)` 往返 | `test_bnb_integration.py`：maxdiff=0 |
| 6 | 注意力注册表（`register_attention_implementation` / `DIFFSYNTH_ATTENTION_IMPLEMENTATION`） | 自定义后端挂载契约（supports_* 声明 + 缺省回退 SDPA） | FA2/FA3/SDPA 三后端切换实证 |
| 7 | 设备抽象（`get_device_name` / `resolve_device` / `torch.cuda` 命名空间） | Mars GPU 即 `cuda`，零适配 | P0 冒烟：device_name / capability / 显存可见 |
| 8 | 分布式并行（`ParallelConfig` / `CFGParallelConfig` / `SequenceParallelConfig` + `mars_dist_groups` 插件） | 2 卡 CFG 1.55x / Ulysses SP 1.43x 真卡通过 | `test_wan21_par.py` |

## 不支持（2）

| # | API | 原因 |
|---|---|---|
| 1 | deepspeed 训练路径（`[training]` extra） | **待移植项**：未移植；训练并行走 FSDP2 原生路线（亦待验证） |
| 2 | ComfyUI 节点包集成（DiffSynth-ComfyUI） | **待调研项**：ComfyUI 本体上 Mars 为独立课题 |

## 本期未覆盖（第三桶，范围裁剪）

- 其余 35 条管线（Flux/Flux2/Flux3、Qwen-Image/2.1、HiDream-O1、Z-Image、Krea2、
  Ideogram4、MiniMax-H3、LTX2/2.5、MAGI-2、Vidu S3、ACE-Step、MiniMax-Music3、MOVA 等）
- LoRA 加载/合并工具链（`diffsynth/utils/lora`）
- 分布式 FSDP2 / EP 轴扩展（CFG / Ulysses SP 已覆盖，见支持 #8）
- 训练 runner（`diffsynth/diffusion/runner` 等；examples/ 脚本在位）
- 音频/音乐模型 I/O 链（torchaudio-mars 依赖在位，管线未验证）