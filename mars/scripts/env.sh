# DiffSynth-Studio on Mars HTHPCC — 运行环境
# 用法: source ~/diffsynth-mars/env.sh
export HPCC_PATH=/opt/hpcc
export CUCC_PATH=/opt/hpcc/tools/cu-bridge
export HPCC_CLANG_PATH=/opt/hpcc/htgpu_llvm/bin
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export PATH=$HOME/diffsynth-venv/bin:/opt/hpcc/bin:/opt/hpcc/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:$HOME/diffsynth-venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
# diffsynth 离线模型解析
export DIFFSYNTH_MODEL_BASE_PATH=$HOME/diffsynth-models
export DIFFSYNTH_SKIP_DOWNLOAD=true
# 注意力后端（缺省自动探测；可覆盖: torch / flash_attention_2 / flash_attention_3）
# export DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch