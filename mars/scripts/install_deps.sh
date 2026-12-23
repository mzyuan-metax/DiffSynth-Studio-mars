#!/bin/bash
# DiffSynth-Studio-mars 依赖安装（离线感知）
# 用法: bash install_deps.sh [wheelhouse目录] [venv目录]
#   wheelhouse 默认 $HOME/diffsynth-wheels（离线轮子目录）
#   venv     默认 $HOME/diffsynth-venv
# 前置: Python 3.12 venv 已建好（conda-py312 或系统 python3.12 -m venv）。
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
WHEELHOUSE="${1:-$HOME/diffsynth-wheels}"
VENV="${2:-$HOME/diffsynth-venv}"

echo "[install_deps] wheelhouse=$WHEELHOUSE venv=$VENV"
[ -d "$WHEELHOUSE" ] || { echo "ERROR: wheelhouse 不存在: $WHEELHOUSE"; exit 1; }
[ -x "$VENV/bin/pip" ] || { echo "ERROR: venv 不存在: $VENV"; exit 1; }

# 全离线安装（真卡机无外网）；Mars 栈轮子与通用轮子同置 wheelhouse 即可
"$VENV/bin/pip" install --no-index --find-links "$WHEELHOUSE" \
    -r "$HERE/../requirements.txt"

echo "[install_deps] 安装 diffsynth 本体（源码树根目录）"
ROOT="$(cd "$HERE/../.." && pwd)"
"$VENV/bin/pip" install --no-index --no-deps "$ROOT"
echo "[install_deps] DONE"