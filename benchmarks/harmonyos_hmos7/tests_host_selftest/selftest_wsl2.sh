#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMP_BIN="/tmp/xpu_hmos7_host_selftest_$$"
trap 'rm -f "${TMP_BIN}"' EXIT

CXX_BIN="${CXX:-clang++}"
if ! command -v "${CXX_BIN}" >/dev/null 2>&1; then
  CXX_BIN="g++"
fi

echo "[selftest] Compiling with ${CXX_BIN} -O3 -std=c++17 -Wall -Wextra -Werror ..."
"${CXX_BIN}" -O3 -std=c++17 -Wall -Wextra -Werror \
  -I"${SCRIPT_DIR}/mock_ndk/include" \
  -I"${PROJ_ROOT}/entry/src/main/cpp" \
  "${PROJ_ROOT}/entry/src/main/cpp/napi_init.cpp" \
  "${PROJ_ROOT}/entry/src/main/cpp/bench_runner.cpp" \
  "${PROJ_ROOT}/entry/src/main/cpp/mslite_kirin_engine.cpp" \
  "${PROJ_ROOT}/entry/src/main/cpp/nnrt_online_engine.cpp" \
  "${SCRIPT_DIR}/mock_ndk_selftest.cpp" \
  -o "${TMP_BIN}"

echo "[selftest] Executing Stage-0 Dual-Path verification on 49 real C99 files + 16 MiB stress corpus ..."
"${TMP_BIN}" "${PROJ_ROOT}/entry/src/main/resources/rawfile/real_c99_49.bin"
