#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RAWFILE_DIR="${PROJ_ROOT}/entry/src/main/resources/rawfile"
RESULTS_DIR="$(cd "${PROJ_ROOT}/.." && pwd)/results"
mkdir -p "${RESULTS_DIR}"

SIGNED_HAP="${SIGNED_HAP_PATH:-${PROJ_ROOT}/entry/build/default/outputs/default/entry-default-signed.hap}"
TIMEOUT_SEC="${TIMEOUT_SEC:-90}"

# 1. Optional build-time MindSpore Lite model conversion (`npu_dfa_16.onnx` -> `npu_dfa_16.ms`)
if command -v converter_lite >/dev/null 2>&1; then
  echo "[hmos7] Converting npu_dfa_16.onnx -> npu_dfa_16.ms ..."
  converter_lite \
    --fmk=ONNX \
    --modelFile="${RAWFILE_DIR}/npu_dfa_16.onnx" \
    --outputFile="${RAWFILE_DIR}/npu_dfa_16" \
    --fp16=on
else
  echo "[hmos7] converter_lite not found; relying on Path 2 (NNRt OH_NNModel online 256x16x16 graph) + packaged .ms if present."
fi

# 2. Install dependencies & assemble release HAP
cd "${PROJ_ROOT}"
echo "[hmos7] Running ohpm install --all ..."
ohpm install --all

echo "[hmos7] Running hvigorw assembleHap (release, arm64-v8a) ..."
hvigorw assembleHap --mode module -p product=default -p buildMode=release --no-daemon

# 3. Deploy & capture HiLog RESULT_JSON via hdc if a target device is attached
if ! command -v hdc >/dev/null 2>&1; then
  echo "[hmos7] hdc not found in PATH; HAP build finished."
  exit 0
fi

TARGETS="$(hdc list targets | tr -d '\r' | grep -v '\[Empty\]' || true)"
if [[ -z "${TARGETS}" ]]; then
  echo "[hmos7] No active target in 'hdc list targets'; upload HAP to Huawei Cloud Debugging or attach device."
  exit 0
fi

if [[ ! -f "${SIGNED_HAP}" ]]; then
  echo "[hmos7] ERROR: Signed HAP not found at ${SIGNED_HAP}. Sign entry-default-unsigned.hap first." >&2
  exit 1
fi

echo "[hmos7] Installing ${SIGNED_HAP} ..."
hdc install -r "${SIGNED_HAP}"
hdc shell hilog -r >/dev/null 2>&1 || true
hdc shell aa start -a EntryAbility -b io.xpucc.hmos7bench

echo "[hmos7] Polling HiLog tag XPU_CC_HMOS7 (timeout ${TIMEOUT_SEC}s) ..."
CAPTURED=""
for ((sec = 0; sec < TIMEOUT_SEC; sec += 2)); do
  sleep 2
  LINE="$(hdc shell 'hilog -x -T XPU_CC_HMOS7' 2>/dev/null | tr -d '\r' | grep -m1 'RESULT_JSON:{' || true)"
  if [[ -n "${LINE}" ]]; then
    CAPTURED="${LINE#*RESULT_JSON:}"
    break
  fi
done

if [[ -z "${CAPTURED}" ]]; then
  echo "[hmos7] ERROR: Timed out waiting for RESULT_JSON in HiLog tag XPU_CC_HMOS7" >&2
  exit 1
fi

OUT_JSON="${RESULTS_DIR}/huawei_hmos7_kirin.json"
python3 - "${CAPTURED}" "${OUT_JSON}" <<'PY'
import json
import pathlib
import sys

obj = json.loads(sys.argv[1])
out_p = pathlib.Path(sys.argv[2])
out_p.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
print(f"[hmos7] Saved verified result JSON to {out_p}")
PY
