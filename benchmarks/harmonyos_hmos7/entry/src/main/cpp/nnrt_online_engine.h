// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "stage0_dfa_reference.h"

namespace xpu_hmos7 {

struct NnrtDeviceRecord {
    size_t id = 0;
    std::string name;
    int type_code = 0;
    std::string type_label;
};

struct NnrtOnlineResult {
    std::string status = "SKIPPED";
    std::string selected_device_name = "NONE";
    std::string selected_device_type = "NONE";
    size_t selected_device_id = 0;
    bool verified_non_cpu_npu = false;
    double graph_compile_ms = 0.0;
    std::string reason;
    std::vector<NnrtDeviceRecord> enumerated_devices;
    CorpusMetrics real_c99;
    CorpusMetrics stress_16mib;
};

NnrtOnlineResult run_nnrt_online_stage0_suite(
    const Stage0Luts &luts,
    const CorpusOracle &c99_oracle,
    const CorpusOracle &stress_oracle,
    int warmup,
    int formal_runs
);

} // namespace xpu_hmos7
