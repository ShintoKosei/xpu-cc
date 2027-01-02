// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace xpu_hmos7 {

// Execute the full dual-path HarmonyOS API 12+ / HMOS 7 Stage-0 benchmark
// (1 warmup + 5 formal runs on 49 real C99 files + 16 MiB stress corpus),
// assert 32-byte alignment & 0 state/brace errors, emit 3x HiLog RESULT_JSON (<= 3,200 B),
// optionally persist JSON to `files_dir + "/huawei_hmos7_kirin.json"`, and return the compact JSON string.
std::string execute_full_kirin_benchmark(
    const uint8_t *c99_raw_bytes,
    size_t c99_raw_len,
    const uint8_t *ms_model_bytes,
    size_t ms_model_len,
    const std::string &files_dir
);

} // namespace xpu_hmos7
