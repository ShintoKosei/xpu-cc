// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "stage0_dfa_reference.h"

namespace xpu_hmos7 {

struct MindSporePathResult {
    std::string status = "SKIPPED";
    std::string delegate = "NONE";
    std::string reason;
    bool fp16_enabled = false;
    double build_ms = 0.0;
    CorpusMetrics real_c99;
    CorpusMetrics stress_16mib;
};

struct MindSporeDualSuiteResult {
    MindSporePathResult kirin_npu;
    MindSporePathResult kirin_cpu;
};

MindSporeDualSuiteResult run_mindspore_lite_suite(
    const uint8_t *ms_model_bytes,
    size_t ms_model_len,
    const CorpusOracle &c99_oracle,
    const CorpusOracle &stress_oracle,
    int warmup,
    int formal_runs
);

} // namespace xpu_hmos7
