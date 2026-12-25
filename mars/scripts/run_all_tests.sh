#!/bin/bash
# DiffSynth-Studio-mars 全功能覆盖测试（一键复现；Mars GPU 真卡）
# 用法: bash mars/scripts/run_all_tests.sh [venv目录] [结果日志]
# 依赖: source mars/scripts/env.sh 已执行或在本脚本内自动加载；模型权重在 DIFFSYNTH_MODEL_BASE_PATH 就位。
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${1:-$HOME/diffsynth-venv}"
OUT="${2:-$ROOT/mars/tests/last_run.log}"
source "$(dirname "$0")/env.sh"
TESTS="$ROOT/mars/tests"
PASS=0; FAIL=0
run() {  # $1=label $2=marker $3...=cmd
  local label="$1" marker="$2"; shift 2
  echo "=== $label ===" | tee -a "$OUT"
  "$@" > "$OUT.tmp" 2>&1
  local rc=$?
  if grep -q "$marker" "$OUT.tmp"; then
    echo "PASS $label" | tee -a "$OUT"; PASS=$((PASS+1))
  else
    echo "FAIL $label (rc=$rc)" | tee -a "$OUT"
    grep -E "Error|Traceback|FAILED" "$OUT.tmp" | tail -5 | tee -a "$OUT"
    FAIL=$((FAIL+1))
  fi
  rm -f "$OUT.tmp"
}
: > "$OUT"
PY="$VENV/bin/python"

# 1. 算子 / 函数 API
run "SD1.5 t2i 512x512 bf16" "SD15_SMOKE_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} TEST_STEPS=20 "$PY" "$TESTS/test_sd15.py"
run "Wan2.1 T2V 832x480 bf16" "WAN21_SMOKE_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} TEST_STEPS=20 "$PY" "$TESTS/test_wan21.py"
run "FA2 vs SDPA 对拍" "ATTN_COMPARE_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_attn_compare.py"
run "hcTriton kernel (RoPE/sigmoid)" "TRITON_SMOKE_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_triton_kernels.py"
run "torchao INT8 量化路径" "TORCHAO_TEST_DONE" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_torchao.py"
run "entropack eager 回退" "ENTROPACK_TEST_DONE" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_entropack.py"
run "bitsandbytes NF4/FP4 集成" "BNB_INTEGRATION_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_bnb_integration.py"
run "inductor/flex 正确性" "INDUCTOR_FLEX_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_inductor_flex.py"
run "S=14040 长序列后端对拍" "LONG_ATTN_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_long_attn.py"
run "量化/稀疏注意力对拍" "QUANT_ATTN_DEEP_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/test_quant_attn_deep.py"
run "roofline 微基准" "MICRO_OK" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPU:-0} "$PY" "$TESTS/perf_micro.py"

# 2. 多卡并行（插件自动生效）
run "2-GPU CFG 并行" "WAN21_PAR_OK mode=cfg" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPUS:-0,1} PAR_MODE=cfg TEST_STEPS=20 \
  "$VENV/bin/torchrun" --standalone --nproc_per_node=2 "$TESTS/test_wan21_par.py"
run "2-GPU Ulysses SP 并行" "WAN21_PAR_OK mode=sp" env CUDA_VISIBLE_DEVICES=${DIFFSYNTH_TEST_GPUS:-0,1} PAR_MODE=sp TEST_STEPS=20 \
  "$VENV/bin/torchrun" --standalone --nproc_per_node=2 "$TESTS/test_wan21_par.py"

echo "===== SUMMARY: PASS=$PASS FAIL=$FAIL =====" | tee -a "$OUT"
echo "log: $OUT"
[ "$FAIL" -eq 0 ]