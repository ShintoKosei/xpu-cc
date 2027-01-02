// SPDX-License-Identifier: Apache-2.0
// Path 2: Official HarmonyOS Neural Network Runtime (`<neural_network_runtime/neural_network_runtime.h>`,
// `<neural_network_runtime/neural_network_core.h>`), linking `libneural_network_core.z.so`.
// Constructs the exact Stage-0 256x16x16 one-hot transition Gather + 4-layer batched MatMul tree
// (+ brace-delta Gather + 4-layer Add tree) directly in C++ via `OH_NNModel` / `OH_NNExecutor`.
// Enumerates `OH_NNDevice_GetAllDevicesID` / `OH_NNDevice_GetName` / `OH_NNDevice_GetType` and
// strictly asserts `devType != OH_NN_CPU` (never silently falls back to CPU masquerading as NPU).

#include "nnrt_online_engine.h"

#include <neural_network_runtime/neural_network_core.h>
#include <neural_network_runtime/neural_network_runtime.h>
#include <neural_network_runtime/neural_network_runtime_type.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace xpu_hmos7 {
namespace {

constexpr int32_t kNnrtBatchTiles = 4096; // Static Da Vinci Cube friendly batch (4096 x 16B = 64 KiB)

const char *device_type_to_str(OH_NN_DeviceType t) {
    switch (t) {
        case OH_NN_CPU:
            return "OH_NN_CPU";
        case OH_NN_GPU:
            return "OH_NN_GPU";
        case OH_NN_ACCELERATOR:
            return "OH_NN_ACCELERATOR";
        default:
            return "OH_NN_OTHERS";
    }
}

bool add_tensor_with_desc(
    OH_NNModel *model,
    OH_NN_DataType dt,
    const int32_t *shape,
    size_t shape_len,
    OH_NN_TensorType tt,
    uint32_t &next_idx,
    uint32_t &out_idx,
    NN_TensorDesc **keep_desc = nullptr
) {
    NN_TensorDesc *desc = OH_NNTensorDesc_Create();
    if (desc == nullptr) {
        return false;
    }
    if (OH_NNTensorDesc_SetDataType(desc, dt) != OH_NN_SUCCESS) {
        OH_NNTensorDesc_Destroy(&desc);
        return false;
    }
    if (shape != nullptr && shape_len > 0u) {
        if (OH_NNTensorDesc_SetShape(desc, shape, shape_len) != OH_NN_SUCCESS) {
            OH_NNTensorDesc_Destroy(&desc);
            return false;
        }
    }
    if (OH_NNTensorDesc_SetFormat(desc, OH_NN_FORMAT_NONE) != OH_NN_SUCCESS) {
        OH_NNTensorDesc_Destroy(&desc);
        return false;
    }
    if (OH_NNModel_AddTensorToModel(model, desc) != OH_NN_SUCCESS) {
        OH_NNTensorDesc_Destroy(&desc);
        return false;
    }
    const uint32_t idx = next_idx++;
    if (OH_NNModel_SetTensorType(model, idx, tt) != OH_NN_SUCCESS) {
        OH_NNTensorDesc_Destroy(&desc);
        return false;
    }
    out_idx = idx;
    if (keep_desc != nullptr) {
        *keep_desc = desc;
    } else {
        OH_NNTensorDesc_Destroy(&desc);
    }
    return true;
}

bool add_gather_axis0_op(
    OH_NNModel *model,
    uint32_t lut_idx,
    uint32_t indices_idx,
    uint32_t axis0_idx,
    uint32_t out_idx
) {
    // OpenHarmony NNRt Gather accepts (input, inputIndices, axis) in inputIndices with empty paramIndices
    // in MindIR/Core schema; fallback tries axis in paramIndices for legacy driver variants.
    uint32_t in3[3] = {lut_idx, indices_idx, axis0_idx};
    uint32_t out1[1] = {out_idx};
    OH_NN_UInt32Array empty_params{nullptr, 0u};
    OH_NN_UInt32Array inputs3{in3, 3u};
    OH_NN_UInt32Array outputs1{out1, 1u};
    if (OH_NNModel_AddOperation(model, OH_NN_OPS_GATHER, &empty_params, &inputs3, &outputs1) == OH_NN_SUCCESS) {
        return true;
    }
    uint32_t in2[2] = {lut_idx, indices_idx};
    uint32_t p1[1] = {axis0_idx};
    OH_NN_UInt32Array params1{p1, 1u};
    OH_NN_UInt32Array inputs2{in2, 2u};
    return OH_NNModel_AddOperation(model, OH_NN_OPS_GATHER, &params1, &inputs2, &outputs1) == OH_NN_SUCCESS;
}

bool add_matmul_op(
    OH_NNModel *model,
    uint32_t a_idx,
    uint32_t b_idx,
    uint32_t trans_a_idx,
    uint32_t trans_b_idx,
    uint32_t act_none_idx,
    uint32_t out_idx
) {
    uint32_t p3[3] = {trans_a_idx, trans_b_idx, act_none_idx};
    uint32_t in2[2] = {a_idx, b_idx};
    uint32_t out1[1] = {out_idx};
    OH_NN_UInt32Array params{p3, 3u};
    OH_NN_UInt32Array inputs{in2, 2u};
    OH_NN_UInt32Array outputs{out1, 1u};
    return OH_NNModel_AddOperation(model, OH_NN_OPS_MATMUL, &params, &inputs, &outputs) == OH_NN_SUCCESS;
}

bool add_add_op(
    OH_NNModel *model,
    uint32_t a_idx,
    uint32_t b_idx,
    uint32_t add_act_idx,
    uint32_t out_idx
) {
    uint32_t p1[1] = {add_act_idx};
    uint32_t in2[2] = {a_idx, b_idx};
    uint32_t out1[1] = {out_idx};
    OH_NN_UInt32Array params{p1, 1u};
    OH_NN_UInt32Array inputs{in2, 2u};
    OH_NN_UInt32Array outputs{out1, 1u};
    return OH_NNModel_AddOperation(model, OH_NN_OPS_ADD, &params, &inputs, &outputs) == OH_NN_SUCCESS;
}

} // namespace

NnrtOnlineResult run_nnrt_online_stage0_suite(
    const Stage0Luts &luts,
    const CorpusOracle &c99_oracle,
    const CorpusOracle &stress_oracle,
    int warmup,
    int formal_runs
) {
    NnrtOnlineResult res;

    // 1. Enumerate all NNRt hardware devices and enforce strict anti-spoofing (`devType != OH_NN_CPU`)
    const size_t *all_ids = nullptr;
    uint32_t dev_count = 0;
    const OH_NN_ReturnCode enum_rc = OH_NNDevice_GetAllDevicesID(&all_ids, &dev_count);
    if (enum_rc != OH_NN_SUCCESS || all_ids == nullptr || dev_count == 0u) {
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_NNDevice_GetAllDevicesID returned count=0 or rc=" + std::to_string(static_cast<int>(enum_rc));
        return res;
    }

    bool found_npu = false;
    size_t chosen_id = 0;
    OH_NN_DeviceType chosen_type = OH_NN_CPU;
    std::string chosen_name;

    for (uint32_t i = 0; i < dev_count; ++i) {
        const size_t did = all_ids[i];
        const char *raw_name = nullptr;
        OH_NN_DeviceType dtype = OH_NN_OTHERS;
        (void)OH_NNDevice_GetName(did, &raw_name);
        (void)OH_NNDevice_GetType(did, &dtype);

        NnrtDeviceRecord rec;
        rec.id = did;
        rec.name = (raw_name != nullptr) ? raw_name : "unknown";
        rec.type_code = static_cast<int>(dtype);
        rec.type_label = device_type_to_str(dtype);
        res.enumerated_devices.push_back(rec);

        // STRICT ANTI-SPOOFING: reject OH_NN_CPU unconditionally!
        if (dtype == OH_NN_CPU) {
            continue;
        }
        // Prefer dedicated NPU (`OH_NN_ACCELERATOR`), allow non-CPU hardware accelerator if no NPU yet
        if (!found_npu || (dtype == OH_NN_ACCELERATOR && chosen_type != OH_NN_ACCELERATOR)) {
            found_npu = true;
            chosen_id = did;
            chosen_type = dtype;
            chosen_name = rec.name;
        }
    }

    if (!found_npu || chosen_type == OH_NN_CPU) {
        res.status = "NO_DEDICATED_NPU_DEVICE";
        res.verified_non_cpu_npu = false;
        res.reason = "All enumerated NNRt devices are OH_NN_CPU; refusing silent CPU fallback";
        return res;
    }

    assert(chosen_type != OH_NN_CPU);
    res.selected_device_id = chosen_id;
    res.selected_device_name = chosen_name;
    res.selected_device_type = device_type_to_str(chosen_type);
    res.verified_non_cpu_npu = true;

    // 2. Construct Stage-0 256x16x16 Gather + 4-layer Batched MatMul (+ Brace Gather + 4-layer Add) graph
    const auto tc0 = std::chrono::steady_clock::now();
    OH_NNModel *model = OH_NNModel_Construct();
    if (model == nullptr) {
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_NNModel_Construct returned null";
        return res;
    }

    // 32-byte aligned scalar parameter buffers
    AlignedBuffer32 axis0_buf(32u);
    AlignedBuffer32 bool_false_buf(32u);
    AlignedBuffer32 act_none_buf(32u);
    axis0_buf.as<int32_t>()[0] = 0;
    bool_false_buf.as<uint8_t>()[0] = 0u;
    act_none_buf.as<int8_t>()[0] = static_cast<int8_t>(OH_NN_FUSED_NONE);

    uint32_t next_idx = 0u;
    uint32_t dfa_lut_idx = 0u;
    uint32_t brace_lut_idx = 0u;
    uint32_t axis0_idx = 0u;
    uint32_t trans_a_idx = 0u;
    uint32_t trans_b_idx = 0u;
    uint32_t matmul_act_idx = 0u;
    uint32_t add_act_idx = 0u;

    const int32_t lut16_shape[3] = {256, 16, 16};
    const int32_t blut_shape[1] = {256};
    const int32_t scalar1_shape[1] = {1};
    const int32_t col_shape[1] = {kNnrtBatchTiles};
    const int32_t mat_shape[3] = {kNnrtBatchTiles, 16, 16};

    NN_TensorDesc *in_descs[16]{};
    NN_TensorDesc *out_mat_desc = nullptr;
    NN_TensorDesc *out_br_desc = nullptr;

    auto cleanup_descs = [&]() {
        for (auto *&d : in_descs) {
            if (d != nullptr) {
                OH_NNTensorDesc_Destroy(&d);
            }
        }
        if (out_mat_desc != nullptr) {
            OH_NNTensorDesc_Destroy(&out_mat_desc);
        }
        if (out_br_desc != nullptr) {
            OH_NNTensorDesc_Destroy(&out_br_desc);
        }
    };

    bool graph_ok =
        add_tensor_with_desc(model, OH_NN_FLOAT32, lut16_shape, 3u, OH_NN_TENSOR, next_idx, dfa_lut_idx) &&
        (OH_NNModel_SetTensorData(model, dfa_lut_idx, luts.lut16_f32.raw(), 256u * 16u * 16u * sizeof(float)) == OH_NN_SUCCESS) &&
        add_tensor_with_desc(model, OH_NN_FLOAT32, blut_shape, 1u, OH_NN_TENSOR, next_idx, brace_lut_idx) &&
        (OH_NNModel_SetTensorData(model, brace_lut_idx, luts.brace_lut_f32.raw(), 256u * sizeof(float)) == OH_NN_SUCCESS) &&
        add_tensor_with_desc(model, OH_NN_INT32, scalar1_shape, 1u, OH_NN_TENSOR, next_idx, axis0_idx) &&
        (OH_NNModel_SetTensorData(model, axis0_idx, axis0_buf.raw(), sizeof(int32_t)) == OH_NN_SUCCESS) &&
        add_tensor_with_desc(model, OH_NN_BOOL, scalar1_shape, 1u, OH_NN_MATMUL_TRANSPOSE_A, next_idx, trans_a_idx) &&
        (OH_NNModel_SetTensorData(model, trans_a_idx, bool_false_buf.raw(), sizeof(uint8_t)) == OH_NN_SUCCESS) &&
        add_tensor_with_desc(model, OH_NN_BOOL, scalar1_shape, 1u, OH_NN_MATMUL_TRANSPOSE_B, next_idx, trans_b_idx) &&
        (OH_NNModel_SetTensorData(model, trans_b_idx, bool_false_buf.raw(), sizeof(uint8_t)) == OH_NN_SUCCESS) &&
        add_tensor_with_desc(model, OH_NN_INT8, scalar1_shape, 1u, OH_NN_MATMUL_ACTIVATION_TYPE, next_idx, matmul_act_idx) &&
        (OH_NNModel_SetTensorData(model, matmul_act_idx, act_none_buf.raw(), sizeof(int8_t)) == OH_NN_SUCCESS) &&
        add_tensor_with_desc(model, OH_NN_INT8, scalar1_shape, 1u, OH_NN_ADD_ACTIVATIONTYPE, next_idx, add_act_idx) &&
        (OH_NNModel_SetTensorData(model, add_act_idx, act_none_buf.raw(), sizeof(int8_t)) == OH_NN_SUCCESS);

    uint32_t col_in_idx[16]{};
    uint32_t dfa_lvl0[16]{};
    uint32_t br_lvl0[16]{};

    for (uint32_t c = 0; graph_ok && c < 16u; ++c) {
        graph_ok =
            add_tensor_with_desc(model, OH_NN_INT32, col_shape, 1u, OH_NN_TENSOR, next_idx, col_in_idx[c], &in_descs[c]) &&
            add_tensor_with_desc(model, OH_NN_FLOAT32, mat_shape, 3u, OH_NN_TENSOR, next_idx, dfa_lvl0[c]) &&
            add_gather_axis0_op(model, dfa_lut_idx, col_in_idx[c], axis0_idx, dfa_lvl0[c]) &&
            add_tensor_with_desc(model, OH_NN_FLOAT32, col_shape, 1u, OH_NN_TENSOR, next_idx, br_lvl0[c]) &&
            add_gather_axis0_op(model, brace_lut_idx, col_in_idx[c], axis0_idx, br_lvl0[c]);
    }

    // 4-layer binary tree of batched [B, 16, 16] MatMul reductions + [B] Brace Add reductions
    std::vector<uint32_t> cur_dfa(dfa_lvl0, dfa_lvl0 + 16);
    std::vector<uint32_t> cur_br(br_lvl0, br_lvl0 + 16);
    uint32_t final_dfa_idx = 0u;
    uint32_t final_br_idx = 0u;

    for (uint32_t layer = 0; graph_ok && layer < 4u; ++layer) {
        const size_t pairs = cur_dfa.size() / 2u;
        std::vector<uint32_t> nxt_dfa(pairs);
        std::vector<uint32_t> nxt_br(pairs);
        for (size_t p = 0; graph_ok && p < pairs; ++p) {
            const bool is_final = (layer == 3u && p == 0u);
            NN_TensorDesc **m_keep = is_final ? &out_mat_desc : nullptr;
            NN_TensorDesc **b_keep = is_final ? &out_br_desc : nullptr;
            graph_ok =
                add_tensor_with_desc(model, OH_NN_FLOAT32, mat_shape, 3u, OH_NN_TENSOR, next_idx, nxt_dfa[p], m_keep) &&
                add_matmul_op(model, cur_dfa[2u * p], cur_dfa[2u * p + 1u], trans_a_idx, trans_b_idx, matmul_act_idx, nxt_dfa[p]) &&
                add_tensor_with_desc(model, OH_NN_FLOAT32, col_shape, 1u, OH_NN_TENSOR, next_idx, nxt_br[p], b_keep) &&
                add_add_op(model, cur_br[2u * p], cur_br[2u * p + 1u], add_act_idx, nxt_br[p]);
        }
        cur_dfa = std::move(nxt_dfa);
        cur_br = std::move(nxt_br);
    }

    if (graph_ok) {
        final_dfa_idx = cur_dfa[0];
        final_br_idx = cur_br[0];
        uint32_t out_indices[2] = {final_dfa_idx, final_br_idx};
        OH_NN_UInt32Array model_inputs{col_in_idx, 16u};
        OH_NN_UInt32Array model_outputs{out_indices, 2u};
        graph_ok =
            (OH_NNModel_SpecifyInputsAndOutputs(model, &model_inputs, &model_outputs) == OH_NN_SUCCESS) &&
            (OH_NNModel_Finish(model) == OH_NN_SUCCESS);
    }

    if (!graph_ok) {
        cleanup_descs();
        OH_NNModel_Destroy(&model);
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_NNModel Stage-0 graph construction failed";
        return res;
    }

    // 3. Compile graph onto the verified hardware NPU (`chosen_id`, `chosen_type != OH_NN_CPU`)
    OH_NNCompilation *comp = OH_NNCompilation_Construct(model);
    if (comp == nullptr) {
        cleanup_descs();
        OH_NNModel_Destroy(&model);
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_NNCompilation_Construct returned null";
        return res;
    }
    (void)OH_NNCompilation_SetDevice(comp, chosen_id);
    (void)OH_NNCompilation_SetPerformanceMode(comp, OH_NN_PERFORMANCE_EXTREME);
    (void)OH_NNCompilation_EnableFloat16(comp, true);

    const OH_NN_ReturnCode build_rc = OH_NNCompilation_Build(comp);
    OH_NNModel_Destroy(&model);
    if (build_rc != OH_NN_SUCCESS) {
        cleanup_descs();
        OH_NNCompilation_Destroy(&comp);
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_NNCompilation_Build on NPU failed with rc=" + std::to_string(static_cast<int>(build_rc));
        return res;
    }

    OH_NNExecutor *exec = OH_NNExecutor_Construct(comp);
    const auto tc1 = std::chrono::steady_clock::now();
    res.graph_compile_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    if (exec == nullptr) {
        cleanup_descs();
        OH_NNCompilation_Destroy(&comp);
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_NNExecutor_Construct returned null";
        return res;
    }

    NN_Tensor *in_tensors[16]{};
    NN_Tensor *out_tensors[2]{};
    auto cleanup_tensors = [&]() {
        for (auto *&t : in_tensors) {
            if (t != nullptr) {
                OH_NNTensor_Destroy(&t);
            }
        }
        for (auto *&t : out_tensors) {
            if (t != nullptr) {
                OH_NNTensor_Destroy(&t);
            }
        }
    };

    bool tensor_ok = true;
    for (uint32_t c = 0; c < 16u; ++c) {
        in_tensors[c] = OH_NNTensor_Create(chosen_id, in_descs[c]);
        if (in_tensors[c] == nullptr || OH_NNTensor_GetDataBuffer(in_tensors[c]) == nullptr) {
            tensor_ok = false;
            break;
        }
    }
    if (tensor_ok) {
        out_tensors[0] = OH_NNTensor_Create(chosen_id, out_mat_desc);
        out_tensors[1] = OH_NNTensor_Create(chosen_id, out_br_desc);
        if (out_tensors[0] == nullptr || out_tensors[1] == nullptr ||
            OH_NNTensor_GetDataBuffer(out_tensors[0]) == nullptr ||
            OH_NNTensor_GetDataBuffer(out_tensors[1]) == nullptr) {
            tensor_ok = false;
        }
    }

    if (!tensor_ok) {
        cleanup_tensors();
        cleanup_descs();
        OH_NNExecutor_Destroy(&exec);
        OH_NNCompilation_Destroy(&comp);
        res.status = "SKIPPED_OR_UNAVAILABLE";
        res.reason = "OH_NNTensor_Create device shared memory allocation failed";
        return res;
    }

    // 32-byte aligned column staging buffers (`posix_memalign(&ptr, 32, ...)`)
    std::array<AlignedBuffer32, 16> col_stage;
    for (auto &b : col_stage) {
        b.allocate(static_cast<size_t>(kNnrtBatchTiles) * sizeof(int32_t));
    }

    auto eval_corpus = [&](const CorpusOracle &oracle, CorpusMetrics &cm, std::string &err) -> bool {
        const size_t total_tiles = oracle.num_tiles;
        const uint8_t *src_u8 = oracle.padded_buf.as<uint8_t>();

        AlignedBuffer32 full_mats(total_tiles * 16u * 16u * sizeof(float));
        AlignedBuffer32 full_braces(total_tiles * sizeof(float));
        float *mats_dst = full_mats.as<float>();
        float *br_dst = full_braces.as<float>();

        auto run_all = [&](bool collect) -> bool {
            const size_t batch_u = static_cast<size_t>(kNnrtBatchTiles);
            for (size_t start = 0; start < total_tiles; start += batch_u) {
                const size_t valid = std::min(batch_u, total_tiles - start);
                for (uint32_t c = 0; c < 16u; ++c) {
                    int32_t *st_col = col_stage[c].as<int32_t>();
                    for (size_t i = 0; i < valid; ++i) {
                        st_col[i] = static_cast<int32_t>(src_u8[(start + i) * 16u + c]);
                    }
                    for (size_t i = valid; i < batch_u; ++i) {
                        st_col[i] = static_cast<int32_t>(' ');
                    }
                    void *dev_in = OH_NNTensor_GetDataBuffer(in_tensors[c]);
                    std::memcpy(dev_in, st_col, batch_u * sizeof(int32_t));
                }

                const OH_NN_ReturnCode rrc = OH_NNExecutor_RunSync(exec, in_tensors, 16u, out_tensors, 2u);
                if (rrc != OH_NN_SUCCESS) {
                    err = "OH_NNExecutor_RunSync failed with rc=" + std::to_string(static_cast<int>(rrc));
                    return false;
                }

                if (collect) {
                    const void *dev_m = OH_NNTensor_GetDataBuffer(out_tensors[0]);
                    const void *dev_b = OH_NNTensor_GetDataBuffer(out_tensors[1]);
                    std::memcpy(mats_dst + start * 256u, dev_m, valid * 256u * sizeof(float));
                    std::memcpy(br_dst + start, dev_b, valid * sizeof(float));
                }
            }
            return true;
        };

        for (int w = 0; w < std::max(1, warmup); ++w) {
            if (!run_all(w == 0)) {
                return false;
            }
        }

        const VerifyCounts ver = oracle.verify_mats_and_braces(mats_dst, 16u, nullptr, br_dst);
        if (ver.state_errors != 0u || ver.brace_errors != 0u) {
            err = "NNRt bit-exactness FAILED: state_errors=" + std::to_string(ver.state_errors) +
                  ", brace_errors=" + std::to_string(ver.brace_errors);
            return false;
        }

        std::vector<double> runs_ms;
        runs_ms.reserve(static_cast<size_t>(formal_runs));
        for (int r = 0; r < formal_runs; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!run_all(false)) {
                return false;
            }
            const auto t1 = std::chrono::steady_clock::now();
            runs_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        cm = compute_latency_metrics(runs_ms, oracle.padded_len, ver);
        return true;
    };

    std::string run_err;
    const bool ok_c99 = eval_corpus(c99_oracle, res.real_c99, run_err);
    const bool ok_s16 = ok_c99 && eval_corpus(stress_oracle, res.stress_16mib, run_err);

    cleanup_tensors();
    cleanup_descs();
    OH_NNExecutor_Destroy(&exec);
    OH_NNCompilation_Destroy(&comp);

    if (!ok_c99 || !ok_s16) {
        res.status = "ERROR";
        res.reason = run_err;
        return res;
    }

    res.status = "PASS";
    return res;
}

} // namespace xpu_hmos7
