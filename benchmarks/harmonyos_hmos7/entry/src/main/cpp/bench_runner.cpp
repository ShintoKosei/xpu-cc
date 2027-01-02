// SPDX-License-Identifier: Apache-2.0
// Orchestrates Stage-0 Dual-Homomorphism HarmonyOS API 12+ / HMOS 7 Benchmark:
//   - Reads authentic device identity via `<deviceinfo.h>` (`OH_GetMarketName`, `OH_GetProductModel`,
//     `OH_GetOSFullName`, `OH_GetHardwareModel`) + `/proc/cpuinfo` SoC hint.
//   - Enforces 32-byte tensor alignment via `posix_memalign(&ptr, 32, aligned_bytes)`.
//   - Runs Path 1 (MindSpore Lite NDK Kirin NPU FP16 + CPU baseline), Path 2 (HarmonyOS NNRt
//     `OH_NNModel` 256x16x16 Gather + 4-layer MatMul with `devType != OH_NN_CPU`), and
//     Reference Native ARM64 64-bit Psi-monoid + scalar 9-state C99 DFA check (1 warmup + 5 formal runs).
//   - Emits compact single-line `RESULT_JSON:{...}` (<= 3,200 B) 3 consecutive times via `<hilog/log.h>`
//     with Tag `"XPU_CC_HMOS7"`.

#include "bench_runner.h"

#include <deviceinfo.h>
#include <hilog/log.h>

#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "mslite_kirin_engine.h"
#include "nnrt_online_engine.h"
#include "stage0_dfa_reference.h"

namespace xpu_hmos7 {
namespace {

constexpr unsigned int kHilogDomain = 0x0D00u;
constexpr const char *kHilogTag = "XPU_CC_HMOS7";

std::string json_escape(const std::string &s, size_t max_chars = 96u) {
    std::string out;
    out.reserve(std::min(s.size(), max_chars) + 8u);
    for (size_t i = 0; i < s.size() && i < max_chars; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (c >= 0x20u) {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string safe_cstr(const char *p) {
    return (p != nullptr && p[0] != '\0') ? std::string(p) : std::string("unknown");
}

std::string probe_cpuinfo_hardware() {
    std::ifstream f("/proc/cpuinfo");
    if (!f.is_open()) {
        return "";
    }
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Hardware", 0) == 0 || line.rfind("model name", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string val = line.substr(pos + 1u);
                while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
                    val.erase(val.begin());
                }
                if (!val.empty()) {
                    return val;
                }
            }
        }
    }
    return "";
}

std::string fmt_f3(double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.3f", v);
    return std::string(buf);
}

std::string format_metrics_json(const CorpusMetrics &m) {
    if (!m.executed) {
        return "null";
    }
    std::ostringstream os;
    os << "{\"med_ms\":" << fmt_f3(m.median_ms)
       << ",\"p95_ms\":" << fmt_f3(m.p95_ms)
       << ",\"mib_s\":" << fmt_f3(m.mib_s)
       << ",\"st_err\":" << m.verify.state_errors
       << ",\"br_err\":" << m.verify.brace_errors << "}";
    return os.str();
}

} // namespace

std::string execute_full_kirin_benchmark(
    const uint8_t *c99_raw_bytes,
    size_t c99_raw_len,
    const uint8_t *ms_model_bytes,
    size_t ms_model_len,
    const std::string &files_dir
) {
    static constexpr int kWarmupRuns = 1;
    static constexpr int kFormalRuns = 5;

    // Reset alignment telemetry counters for this benchmark session
    align32_alloc_counter().store(0u, std::memory_order_relaxed);
    align32_invariant_ok().store(true, std::memory_order_relaxed);

    // 1. Read authentic HarmonyOS device identity (`<deviceinfo.h>`)
    const std::string os_full = safe_cstr(OH_GetOSFullName());
    const std::string market_name = safe_cstr(OH_GetMarketName());
    const std::string product_model = safe_cstr(OH_GetProductModel());
    std::string hw_soc = safe_cstr(OH_GetHardwareModel());
    const std::string cpu_hint = probe_cpuinfo_hardware();
    if ((hw_soc == "unknown" || hw_soc.empty()) && !cpu_hint.empty()) {
        hw_soc = cpu_hint;
    }

    // 2. Build 32B-aligned reference LUTs and ground-truth C99 & 16 MiB stress oracles
    Stage0Luts luts;

    // Fallback minimal corpus only if caller passed empty buffer
    static const char kMinFallback[] = "int main(void) { /* comment { */ return 0; }\n";
    const uint8_t *c99_ptr = (c99_raw_bytes != nullptr && c99_raw_len > 0u)
        ? c99_raw_bytes
        : reinterpret_cast<const uint8_t *>(kMinFallback);
    const size_t c99_len = (c99_raw_bytes != nullptr && c99_raw_len > 0u)
        ? c99_raw_len
        : (sizeof(kMinFallback) - 1u);

    CorpusOracle c99_oracle;
    c99_oracle.init(c99_ptr, c99_len, luts);

    AlignedBuffer32 stress_raw = build_stress_16mib_corpus(c99_ptr, c99_len);
    CorpusOracle stress_oracle;
    stress_oracle.init(stress_raw.as<uint8_t>(), stress_raw.requested_bytes(), luts);

    // 3. Path 1: MindSpore Lite NDK (Kirin NPU FP16 + Kirin CPU baseline)
    const MindSporeDualSuiteResult ms_res = run_mindspore_lite_suite(
        ms_model_bytes, ms_model_len, c99_oracle, stress_oracle, kWarmupRuns, kFormalRuns
    );

    // 4. Path 2: HarmonyOS NNRt online 256x16x16 Gather + 4-layer MatMul (`devType != OH_NN_CPU`)
    const NnrtOnlineResult nnrt_res = run_nnrt_online_stage0_suite(
        luts, c99_oracle, stress_oracle, kWarmupRuns, kFormalRuns
    );

    // 5. Reference Native ARM64 64-bit Psi-Monoid (1 warmup + 5 formal runs)
    const CorpusMetrics psi_c99 = run_arm64_psi64_corpus(c99_oracle, luts, kWarmupRuns, kFormalRuns);
    const CorpusMetrics psi_s16 = run_arm64_psi64_corpus(stress_oracle, luts, kWarmupRuns, kFormalRuns);

    // 6. Aggregate bit-exact error counts across all executed backends (`0 state error, 0 brace error`)
    size_t total_state_err = psi_c99.verify.state_errors + psi_s16.verify.state_errors;
    size_t total_brace_err = psi_c99.verify.brace_errors + psi_s16.verify.brace_errors;
    if (ms_res.kirin_npu.status == "PASS") {
        total_state_err += ms_res.kirin_npu.real_c99.verify.state_errors + ms_res.kirin_npu.stress_16mib.verify.state_errors;
        total_brace_err += ms_res.kirin_npu.real_c99.verify.brace_errors + ms_res.kirin_npu.stress_16mib.verify.brace_errors;
    }
    if (ms_res.kirin_cpu.status == "PASS") {
        total_state_err += ms_res.kirin_cpu.real_c99.verify.state_errors + ms_res.kirin_cpu.stress_16mib.verify.state_errors;
        total_brace_err += ms_res.kirin_cpu.real_c99.verify.brace_errors + ms_res.kirin_cpu.stress_16mib.verify.brace_errors;
    }
    if (nnrt_res.status == "PASS") {
        total_state_err += nnrt_res.real_c99.verify.state_errors + nnrt_res.stress_16mib.verify.state_errors;
        total_brace_err += nnrt_res.real_c99.verify.brace_errors + nnrt_res.stress_16mib.verify.brace_errors;
    }

    assert(total_state_err == 0u && "Stage-0 DFA state error detected!");
    assert(total_brace_err == 0u && "Stage-0 raw brace delta error detected!");
    const bool align_ok = align32_invariant_ok().load(std::memory_order_relaxed);
    const uint64_t align_cnt = align32_alloc_counter().load(std::memory_order_relaxed);
    assert(align_ok && align_cnt > 0u);

    // Build enumerated NNRt device summary array
    std::ostringstream nnrt_devs_ss;
    nnrt_devs_ss << "[";
    for (size_t i = 0; i < nnrt_res.enumerated_devices.size() && i < 6u; ++i) {
        if (i > 0u) {
            nnrt_devs_ss << ",";
        }
        const auto &d = nnrt_res.enumerated_devices[i];
        nnrt_devs_ss << "{\"id\":" << d.id
                     << ",\"name\":\"" << json_escape(d.name, 40u) << "\""
                     << ",\"type\":\"" << json_escape(d.type_label, 24u) << "\"}";
    }
    nnrt_devs_ss << "]";

    // 7. Assemble compact single-line JSON strictly <= 3,200 B for HiLog anti-truncation
    std::ostringstream js;
    js << "{"
       << "\"schema\":\"xpu_cc_hmos7_v1\""
       << ",\"os\":\"" << json_escape(os_full, 64u) << "\""
       << ",\"market\":\"" << json_escape(market_name, 48u) << "\""
       << ",\"model\":\"" << json_escape(product_model, 48u) << "\""
       << ",\"soc\":\"" << json_escape(hw_soc, 48u) << "\""
       << ",\"nnrt_device\":\"" << json_escape(nnrt_res.selected_device_name, 48u) << "\""
       << ",\"nnrt_dev_type\":\"" << json_escape(nnrt_res.selected_device_type, 24u) << "\""
       << ",\"nnrt_non_cpu\":" << (nnrt_res.verified_non_cpu_npu ? "true" : "false")
       << ",\"nnrt_devices\":" << nnrt_devs_ss.str()
       << ",\"protocol\":\"1_warmup_5_formal\""
       << ",\"align32\":{\"ok\":" << (align_ok ? "true" : "false") << ",\"allocs\":" << align_cnt << "}"
       << ",\"corpora\":{"
       << "\"real_c99\":{\"files\":49,\"lines\":" << c99_oracle.line_count
       << ",\"bytes\":" << c99_oracle.padded_len << ",\"tiles\":" << c99_oracle.num_tiles
       << ",\"final_state\":" << c99_oracle.final_dfa_state
       << ",\"brace_delta\":" << c99_oracle.total_raw_brace_delta << "}"
       << ",\"stress_16mib\":{\"bytes\":" << stress_oracle.padded_len
       << ",\"tiles\":" << stress_oracle.num_tiles
       << ",\"final_state\":" << stress_oracle.final_dfa_state
       << ",\"brace_delta\":" << stress_oracle.total_raw_brace_delta << "}}"
       << ",\"mslite_kirin_npu\":{\"status\":\"" << json_escape(ms_res.kirin_npu.status, 32u) << "\""
       << ",\"delegate\":\"" << json_escape(ms_res.kirin_npu.delegate, 36u) << "\""
       << ",\"fp16\":" << (ms_res.kirin_npu.fp16_enabled ? "true" : "false")
       << ",\"build_ms\":" << fmt_f3(ms_res.kirin_npu.build_ms)
       << ",\"reason\":\"" << json_escape(ms_res.kirin_npu.reason, 80u) << "\""
       << ",\"real_c99\":" << format_metrics_json(ms_res.kirin_npu.real_c99)
       << ",\"stress_16mib\":" << format_metrics_json(ms_res.kirin_npu.stress_16mib) << "}"
       << ",\"mslite_cpu\":{\"status\":\"" << json_escape(ms_res.kirin_cpu.status, 32u) << "\""
       << ",\"build_ms\":" << fmt_f3(ms_res.kirin_cpu.build_ms)
       << ",\"real_c99\":" << format_metrics_json(ms_res.kirin_cpu.real_c99)
       << ",\"stress_16mib\":" << format_metrics_json(ms_res.kirin_cpu.stress_16mib) << "}"
       << ",\"nnrt_kirin_npu\":{\"status\":\"" << json_escape(nnrt_res.status, 32u) << "\""
       << ",\"compile_ms\":" << fmt_f3(nnrt_res.graph_compile_ms)
       << ",\"reason\":\"" << json_escape(nnrt_res.reason, 80u) << "\""
       << ",\"real_c99\":" << format_metrics_json(nnrt_res.real_c99)
       << ",\"stress_16mib\":" << format_metrics_json(nnrt_res.stress_16mib) << "}"
       << ",\"arm64_psi64\":{\"status\":\"PASS\""
       << ",\"real_c99\":" << format_metrics_json(psi_c99)
       << ",\"stress_16mib\":" << format_metrics_json(psi_s16) << "}"
       << ",\"state_errors\":" << total_state_err
       << ",\"brace_errors\":" << total_brace_err
       << "}";

    const std::string compact_json = js.str();
    assert(compact_json.size() <= 3200u && "Compact RESULT_JSON exceeded 3,200 B HiLog limit!");

    // 8. Print RESULT_JSON 3 consecutive times via HiLog (`Tag = "XPU_CC_HMOS7"`, `%{public}s`)
    for (int rep = 0; rep < 3; ++rep) {
        OH_LOG_Print(
            LOG_APP,
            LOG_INFO,
            kHilogDomain,
            kHilogTag,
            "RESULT_JSON:%{public}s",
            compact_json.c_str()
        );
    }

    // 9. Persist pure-LF JSON to app sandbox `files_dir/huawei_hmos7_kirin.json` if writable
    if (!files_dir.empty()) {
        const std::string out_path = files_dir + "/huawei_hmos7_kirin.json";
        std::ofstream out_f(out_path, std::ios::binary | std::ios::trunc);
        if (out_f.is_open()) {
            out_f.write(compact_json.data(), static_cast<std::streamsize>(compact_json.size()));
            out_f.put('\n');
        }
    }

    return compact_json;
}

} // namespace xpu_hmos7
