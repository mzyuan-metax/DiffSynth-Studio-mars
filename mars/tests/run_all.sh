#!/usr/bin/env bash
# DiffSynth-Studio-mars functional test runner (one-click wrapper).
# Wraps mars/scripts/run_all_tests.sh (13 checks) with flock GPU discipline.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LOCK="${DIFFSYNTH_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${DIFFSYNTH_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export DIFFSYNTH_TEST_LOCKED=1
    exec flock -w "${DIFFSYNTH_TEST_LOCK_TIMEOUT:-7200}" "$LOCK" bash "$0" "$@"
fi
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export DIFFSYNTH_TEST_GPU="${DIFFSYNTH_TEST_GPU:-1}"
export DIFFSYNTH_TEST_GPUS="${DIFFSYNTH_TEST_GPUS:-0,1}"
bash "$REPO/mars/scripts/run_all_tests.sh" "${1:-$HOME/diffsynth-venv}" "${2:-$REPO/mars/tests/last_run.log}"
rc=$?
ht-smi 2>/dev/null | tail -6
exit $rc
