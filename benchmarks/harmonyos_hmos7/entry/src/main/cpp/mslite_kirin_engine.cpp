// SPDX-License-Identifier: Apache-2.0
// Path 1: Official HarmonyOS MindSpore Lite NDK (`<mindspore/model.h>`, `<mindspore/context.h>`)
// Links against `libmindspore_lite_ndk.z.so`.
// Configures `OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_KIRIN_NPU)` with FP16 systolic acceleration
// (`OH_AI_DeviceInfoSetEnableFP16(..., true)`), plus pure `OH_AI_DEVICETYPE_CPU` on-device baseline.
// Strict anti-spoofing: NPU context never attaches a fallback CPU DeviceInfo.

#include "mslite_kirin_engine.h"

#include <mindspore/context.h>
#include <mindspore/data_type.h>
#include <mindspore/model.h>
#include <mindspore/status.h>
#include <mindspore/tensor.h>
#include <mindspore/types.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace xpu_hmos7 {
namespace {

constexpr size_t kMsBatchTiles = 4096u; // 64 KiB per NPU dispatch batch

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    uint32_t exp = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

bool execute_mslite_corpus(
    OH_AI_ModelHandle model,
    const CorpusOracle &oracle,
    int warmup,
    int formal_runs,
    CorpusMetrics &out_metrics,
    std::string &err_msg
) {
    const size_t total_tiles = oracle.num_tiles;
    const uint8_t *src_u8 = oracle.padded_buf.as<uint8_t>();

    // 32-byte aligned staging buffers for input batch and full verification outputs
    AlignedBuffer32 batch_i64_buf(kMsBatchTiles * 16u * sizeof(int64_t));
    AlignedBuffer32 batch_i32_buf(kMsBatchTiles * 16u * sizeof(int32_t));
    AlignedBuffer32 full_mats_buf(total_tiles * 9u * 9u * sizeof(float));
    AlignedBuffer32 full_braces_buf(total_tiles * sizeof(int64_t));

    int64_t *batch_i64 = batch_i64_buf.as<int64_t>();
    int32_t *batch_i32 = batch_i32_buf.as<int32_t>();
    float *full_mats = full_mats_buf.as<float>();
    int64_t *full_braces = full_braces_buf.as<int64_t>();

    size_t current_shape_b = 0;

    auto dispatch_all_batches = [&](bool collect_outputs) -> bool {
        for (size_t start = 0; start < total_tiles; start += kMsBatchTiles) {
            const size_t b_tiles = std::min(kMsBatchTiles, total_tiles - start);
            OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model);
            if (inputs.handle_num < 1u || inputs.handle_list == nullptr) {
                err_msg = "OH_AI_ModelGetInputs returned empty handle array";
                return false;
            }

            if (current_shape_b != b_tiles) {
                OH_AI_ShapeInfo shape_info{};
                shape_info.shape_num = 2u;
                shape_info.shape[0] = static_cast<int64_t>(b_tiles);
                shape_info.shape[1] = 16;
                const OH_AI_Status r_st = OH_AI_ModelResize(model, inputs, &shape_info, 1u);
                if (r_st != OH_AI_STATUS_SUCCESS) {
                    err_msg = "OH_AI_ModelResize failed with status=" + std::to_string(static_cast<int>(r_st));
                    return false;
                }
                current_shape_b = b_tiles;
                inputs = OH_AI_ModelGetInputs(model);
            }

            OH_AI_TensorHandle in_t = inputs.handle_list[0];
            const OH_AI_DataType in_dt = OH_AI_TensorGetDataType(in_t);
            void *in_dst = OH_AI_TensorGetMutableData(in_t);
            if (in_dst == nullptr) {
                err_msg = "OH_AI_TensorGetMutableData(input[0]) returned null";
                return false;
            }

            const uint8_t *batch_src = src_u8 + start * 16u;
            const size_t elem_cnt = b_tiles * 16u;
            if (in_dt == OH_AI_DATATYPE_NUMBERTYPE_INT32) {
                for (size_t i = 0; i < elem_cnt; ++i) {
                    batch_i32[i] = static_cast<int32_t>(batch_src[i]);
                }
                std::memcpy(in_dst, batch_i32, elem_cnt * sizeof(int32_t));
            } else if (in_dt == OH_AI_DATATYPE_NUMBERTYPE_UINT8) {
                std::memcpy(in_dst, batch_src, elem_cnt);
            } else {
                for (size_t i = 0; i < elem_cnt; ++i) {
                    batch_i64[i] = static_cast<int64_t>(batch_src[i]);
                }
                std::memcpy(in_dst, batch_i64, elem_cnt * sizeof(int64_t));
            }

            OH_AI_TensorHandleArray outputs{};
            const OH_AI_Status p_st = OH_AI_ModelPredict(model, inputs, &outputs, nullptr, nullptr);
            if (p_st != OH_AI_STATUS_SUCCESS || outputs.handle_num < 2u || outputs.handle_list == nullptr) {
                err_msg = "OH_AI_ModelPredict failed with status=" + std::to_string(static_cast<int>(p_st));
                return false;
            }

            if (collect_outputs) {
                OH_AI_TensorHandle out_m = outputs.handle_list[0];
                OH_AI_TensorHandle out_b = outputs.handle_list[1];
                const void *m_ptr = OH_AI_TensorGetData(out_m);
                const void *b_ptr = OH_AI_TensorGetData(out_b);
                if (m_ptr == nullptr || b_ptr == nullptr) {
                    err_msg = "OH_AI_TensorGetData(outputs) returned null";
                    return false;
                }

                float *dst_m = full_mats + start * 81u;
                const OH_AI_DataType m_dt = OH_AI_TensorGetDataType(out_m);
                if (m_dt == OH_AI_DATATYPE_NUMBERTYPE_FLOAT16) {
                    const auto *h_src = static_cast<const uint16_t *>(m_ptr);
                    for (size_t i = 0; i < b_tiles * 81u; ++i) {
                        dst_m[i] = fp16_bits_to_f32(h_src[i]);
                    }
                } else {
                    std::memcpy(dst_m, m_ptr, b_tiles * 81u * sizeof(float));
                }

                int64_t *dst_b = full_braces + start;
                const OH_AI_DataType b_dt = OH_AI_TensorGetDataType(out_b);
                if (b_dt == OH_AI_DATATYPE_NUMBERTYPE_INT64) {
                    std::memcpy(dst_b, b_ptr, b_tiles * sizeof(int64_t));
                } else if (b_dt == OH_AI_DATATYPE_NUMBERTYPE_INT32) {
                    const auto *i32_src = static_cast<const int32_t *>(b_ptr);
                    for (size_t i = 0; i < b_tiles; ++i) {
                        dst_b[i] = static_cast<int64_t>(i32_src[i]);
                    }
                } else if (b_dt == OH_AI_DATATYPE_NUMBERTYPE_FLOAT16) {
                    const auto *h_src = static_cast<const uint16_t *>(b_ptr);
                    for (size_t i = 0; i < b_tiles; ++i) {
                        dst_b[i] = static_cast<int64_t>(std::llround(fp16_bits_to_f32(h_src[i])));
                    }
                } else {
                    const auto *f_src = static_cast<const float *>(b_ptr);
                    for (size_t i = 0; i < b_tiles; ++i) {
                        dst_b[i] = static_cast<int64_t>(std::llround(f_src[i]));
                    }
                }
            }
        }
        return true;
    };

    for (int w = 0; w < std::max(1, warmup); ++w) {
        if (!dispatch_all_batches(w == 0)) {
            return false;
        }
    }

    const VerifyCounts ver = oracle.verify_mats_and_braces(full_mats, 9u, full_braces, nullptr);
    if (ver.state_errors != 0u || ver.brace_errors != 0u) {
        err_msg = "Bit-exactness mismatch: state_errors=" + std::to_string(ver.state_errors) +
                  ", brace_errors=" + std::to_string(ver.brace_errors);
        return false;
    }

    std::vector<double> runs_ms;
    runs_ms.reserve(static_cast<size_t>(formal_runs));
    for (int r = 0; r < formal_runs; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!dispatch_all_batches(false)) {
            return false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        runs_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    out_metrics = compute_latency_metrics(runs_ms, oracle.padded_len, ver);
    return true;
}

MindSporePathResult run_single_mslite_target(
    const AlignedBuffer32 &aligned_ms_buf,
    size_t ms_len,
    bool use_kirin_npu,
    const CorpusOracle &c99_oracle,
    const CorpusOracle &stress_oracle,
    int warmup,
    int formal_runs
) {
    MindSporePathResult res;
    res.fp16_enabled = use_kirin_npu;

    OH_AI_ContextHandle ctx = OH_AI_ContextCreate();
    if (ctx == nullptr) {
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_AI_ContextCreate returned null";
        return res;
    }
    OH_AI_ContextSetThreadNum(ctx, 4);

    if (use_kirin_npu) {
        // Primary Kirin NPU delegate with FP16 systolic acceleration enabled (`OH_AI_DEVICETYPE_KIRIN_NPU`).
        // IMPORTANT: We deliberately do NOT add an OH_AI_DEVICETYPE_CPU fallback to this context,
        // ensuring zero silent CPU fallback masquerading as Kirin NPU.
        OH_AI_DeviceInfoHandle npu_dev = OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_KIRIN_NPU);
        if (npu_dev == nullptr) {
            OH_AI_ContextDestroy(&ctx);
            res.status = "SKIPPED_OR_UNAVAILABLE";
            res.delegate = "OH_AI_DEVICETYPE_KIRIN_NPU";
            res.reason = "OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_KIRIN_NPU) returned null";
            return res;
        }
        OH_AI_DeviceInfoSetEnableFP16(npu_dev, true);
        OH_AI_ContextAddDeviceInfo(ctx, npu_dev);
        res.delegate = "OH_AI_DEVICETYPE_KIRIN_NPU";
    } else {
        OH_AI_DeviceInfoHandle cpu_dev = OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
        if (cpu_dev == nullptr) {
            OH_AI_ContextDestroy(&ctx);
            res.status = "SKIPPED_OR_UNAVAILABLE";
            res.delegate = "OH_AI_DEVICETYPE_CPU";
            res.reason = "OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU) returned null";
            return res;
        }
        OH_AI_DeviceInfoSetEnableFP16(cpu_dev, false);
        OH_AI_ContextAddDeviceInfo(ctx, cpu_dev);
        res.delegate = "OH_AI_DEVICETYPE_CPU";
    }

    OH_AI_ModelHandle model = OH_AI_ModelCreate();
    if (model == nullptr) {
        OH_AI_ContextDestroy(&ctx);
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_AI_ModelCreate returned null";
        return res;
    }

    const auto tb0 = std::chrono::steady_clock::now();
    OH_AI_Status bst = OH_AI_ModelBuild(model, aligned_ms_buf.raw(), ms_len, OH_AI_MODELTYPE_MINDIR, ctx);

    // On pure HarmonyOS NEXT / API 12+, Kirin Da Vinci NPU is also exposed via dedicated NNRt Accelerator
    // (`OH_AI_CreateNNRTDeviceInfoByType(OH_AI_NNRTDEVICE_ACCELERATOR)`). If direct KIRIN_NPU enum returns
    // unsupported, try dedicated NPU-only NNRt Accelerator (still zero CPU fallback!).
    if (bst != OH_AI_STATUS_SUCCESS && use_kirin_npu) {
        OH_AI_ModelDestroy(&model);
        OH_AI_ContextDestroy(&ctx);

        ctx = OH_AI_ContextCreate();
        OH_AI_DeviceInfoHandle nnrt_acc = OH_AI_CreateNNRTDeviceInfoByType(OH_AI_NNRTDEVICE_ACCELERATOR);
        if (ctx != nullptr && nnrt_acc != nullptr) {
            OH_AI_DeviceInfoSetEnableFP16(nnrt_acc, true);
            OH_AI_ContextAddDeviceInfo(ctx, nnrt_acc);
            model = OH_AI_ModelCreate();
            if (model != nullptr) {
                bst = OH_AI_ModelBuild(model, aligned_ms_buf.raw(), ms_len, OH_AI_MODELTYPE_MINDIR, ctx);
                if (bst == OH_AI_STATUS_SUCCESS) {
                    res.delegate = "OH_AI_DEVICETYPE_NNRT_ACCELERATOR";
                }
            }
        }
    }

    const auto tb1 = std::chrono::steady_clock::now();
    res.build_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

    if (bst != OH_AI_STATUS_SUCCESS || model == nullptr) {
        if (model != nullptr) {
            OH_AI_ModelDestroy(&model);
        }
        if (ctx != nullptr) {
            OH_AI_ContextDestroy(&ctx);
        }
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_AI_ModelBuild failed with status=" + std::to_string(static_cast<int>(bst));
        return res;
    }

    std::string err;
    const bool ok_c99 = execute_mslite_corpus(model, c99_oracle, warmup, formal_runs, res.real_c99, err);
    const bool ok_s16 = ok_c99 && execute_mslite_corpus(model, stress_oracle, warmup, formal_runs, res.stress_16mib, err);

    OH_AI_ModelDestroy(&model);
    OH_AI_ContextDestroy(&ctx);

    if (!ok_c99 || !ok_s16) {
        res.status = "ERROR";
        res.reason = err;
        return res;
    }

    res.status = "PASS";
    return res;
}

} // namespace

MindSporeDualSuiteResult run_mindspore_lite_suite(
    const uint8_t *ms_model_bytes,
    size_t ms_model_len,
    const CorpusOracle &c99_oracle,
    const CorpusOracle &stress_oracle,
    int warmup,
    int formal_runs
) {
    MindSporeDualSuiteResult out;
    if (ms_model_bytes == nullptr || ms_model_len == 0u) {
        out.kirin_npu.status = "MS_MODEL_NOT_PACKAGED";
        out.kirin_npu.delegate = "OH_AI_DEVICETYPE_KIRIN_NPU";
        out.kirin_npu.reason = "rawfile/npu_dfa_16.ms absent; run converter_lite or use Path 2 NNRt online graph";
        out.kirin_cpu.status = "MS_MODEL_NOT_PACKAGED";
        out.kirin_cpu.delegate = "OH_AI_DEVICETYPE_CPU";
        out.kirin_cpu.reason = "rawfile/npu_dfa_16.ms absent";
        return out;
    }

    AlignedBuffer32 aligned_ms(ms_model_len);
    std::memcpy(aligned_ms.raw(), ms_model_bytes, ms_model_len);

    out.kirin_npu = run_single_mslite_target(
        aligned_ms, ms_model_len, true, c99_oracle, stress_oracle, warmup, formal_runs
    );
    out.kirin_cpu = run_single_mslite_target(
        aligned_ms, ms_model_len, false, c99_oracle, stress_oracle, warmup, formal_runs
    );
    return out;
}

} // namespace xpu_hmos7
