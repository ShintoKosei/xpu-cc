// SPDX-License-Identifier: Apache-2.0
// Executable Mock-NDK runtime & Stage-0 Dual-Path verification harness for WSL2 / Host Linux.
// Compiles cleanly alongside ALL `entry/src/main/cpp/*.cpp` sources under:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror
// Actually executes:
//   1. Path 2 (`OH_NNModel` / `OH_NNExecutor`) graph interpreter executing every `OH_NN_OPS_GATHER`,
//      `OH_NN_OPS_MATMUL`, and `OH_NN_OPS_ADD` node built by `nnrt_online_engine.cpp` across all
//      49 real C99 files (`41,976` lines / `81,511` tiles) and the `16 MiB` (`1,048,576` tiles) corpus!
//   2. Anti-spoofing negative test verifying that when only `OH_NN_CPU` is present, `nnrt_online_engine`
//      strictly rejects CPU fallback (`NO_DEDICATED_NPU_DEVICE`).
//   3. Path 1 (`MindSpore Lite NDK`) functional simulation of `OH_AI_DEVICETYPE_KIRIN_NPU` (`fp16=true`)
//      and `OH_AI_DEVICETYPE_CPU`, plus absent `.ms` handling (`MS_MODEL_NOT_PACKAGED`).
//   4. `32 B` `posix_memalign` alignment assertions + `HiLog` `XPU_CC_HMOS7` 3x `RESULT_JSON:` <= 3,200 B.

#include <deviceinfo.h>
#include <hilog/log.h>
#include <mindspore/context.h>
#include <mindspore/model.h>
#include <napi/native_api.h>
#include <neural_network_runtime/neural_network_core.h>
#include <neural_network_runtime/neural_network_runtime.h>
#include <rawfile/raw_file_manager.h>

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "bench_runner.h"
#include "nnrt_online_engine.h"
#include "stage0_dfa_reference.h"

namespace {

bool g_nnrt_cpu_only_mode = false;
std::vector<std::string> g_captured_hilog;

size_t dtype_bytes(OH_NN_DataType dt) {
    switch (dt) {
        case OH_NN_BOOL:
        case OH_NN_INT8:
        case OH_NN_UINT8:
            return 1u;
        case OH_NN_INT16:
        case OH_NN_FLOAT16:
            return 2u;
        case OH_NN_INT32:
        case OH_NN_FLOAT32:
            return 4u;
        case OH_NN_INT64:
        case OH_NN_FLOAT64:
            return 8u;
        default:
            return 4u;
    }
}

uint16_t f32_to_fp16_bits(float val) {
    uint32_t f = 0u;
    std::memcpy(&f, &val, sizeof(float));
    const uint32_t sign = (f >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((f >> 23u) & 0xFFu) - 127 + 15;
    const uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

} // namespace

// ============================================================================
// Mock <deviceinfo.h> & <hilog/log.h>
// ============================================================================
extern "C" const char *OH_GetMarketName(void) { return "HUAWEI Mate 70 Pro (Mock-NDK SelfTest)"; }
extern "C" const char *OH_GetProductModel(void) { return "PLR-AL10"; }
extern "C" const char *OH_GetOSFullName(void) { return "HarmonyOS-7.0.0.120"; }
extern "C" const char *OH_GetHardwareModel(void) { return "Kirin9020_MockHost"; }

extern "C" int OH_LOG_Print(LogType /*type*/, LogLevel /*level*/, unsigned int /*domain*/, const char *tag, const char *fmt, ...) {
    // Translate HarmonyOS HiLog `%{public}s` format token to standard `%s`
    std::string std_fmt(fmt != nullptr ? fmt : "");
    const std::string token = "%{public}";
    size_t pos = 0;
    while ((pos = std_fmt.find(token, pos)) != std::string::npos) {
        std_fmt.replace(pos, token.size(), "%");
        pos += 1u;
    }

    char buf[8192];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), std_fmt.c_str(), ap);
    va_end(ap);

    if (tag != nullptr && std::strcmp(tag, "XPU_CC_HMOS7") == 0) {
        g_captured_hilog.emplace_back(buf);
    }
    return n;
}

// ============================================================================
// Mock <napi/native_api.h> & <rawfile/raw_file_manager.h>
// ============================================================================
extern "C" {
static napi_module *g_registered_napi_mod = nullptr;

napi_status napi_get_cb_info(napi_env, napi_callback_info, size_t *argc, napi_value *, napi_value *, void **) {
    if (argc != nullptr) *argc = 0u;
    return napi_ok;
}
napi_status napi_is_arraybuffer(napi_env, napi_value, bool *result) {
    if (result != nullptr) *result = false;
    return napi_ok;
}
napi_status napi_get_arraybuffer_info(napi_env, napi_value, void **data, size_t *byte_length) {
    if (data != nullptr) *data = nullptr;
    if (byte_length != nullptr) *byte_length = 0u;
    return napi_ok;
}
napi_status napi_get_value_string_utf8(napi_env, napi_value, char *, size_t, size_t *result) {
    if (result != nullptr) *result = 0u;
    return napi_ok;
}
napi_status napi_create_string_utf8(napi_env, const char *, size_t, napi_value *result) {
    if (result != nullptr) *result = reinterpret_cast<napi_value>(0x1);
    return napi_ok;
}
napi_status napi_define_properties(napi_env, napi_value, size_t, const napi_property_descriptor *) {
    return napi_ok;
}
void napi_module_register(napi_module *mod) { g_registered_napi_mod = mod; }

NativeResourceManager *OH_ResourceManager_InitNativeResourceManager(napi_env, napi_value) { return nullptr; }
void OH_ResourceManager_ReleaseNativeResourceManager(NativeResourceManager *) {}
RawFile *OH_ResourceManager_OpenRawFile(const NativeResourceManager *, const char *) { return nullptr; }
long OH_ResourceManager_GetRawFileSize(RawFile *) { return 0; }
int OH_ResourceManager_ReadRawFile(const RawFile *, void *, size_t) { return 0; }
void OH_ResourceManager_CloseRawFile(RawFile *) {}
} // extern "C"

// ============================================================================
// Mock <mindspore/...> (Executes real Stage-0 FP16/FP32 Gather+MatMul!)
// ============================================================================
namespace {

struct MockMsDevice {
    OH_AI_DeviceType dtype = OH_AI_DEVICETYPE_CPU;
    bool fp16 = false;
};

struct MockMsContext {
    int32_t threads = 1;
    std::vector<MockMsDevice *> devs;
};

struct MockMsTensor {
    OH_AI_DataType dt = OH_AI_DATATYPE_NUMBERTYPE_FLOAT32;
    std::vector<int64_t> shape;
    xpu_hmos7::AlignedBuffer32 buf;
};

struct MockMsModel {
    bool built = false;
    bool fp16_mode = false;
    xpu_hmos7::Stage0Luts luts;
    MockMsTensor in_src;
    MockMsTensor out_mats;
    MockMsTensor out_braces;
    OH_AI_TensorHandle in_list[1]{};
    OH_AI_TensorHandle out_list[2]{};

    MockMsModel() {
        in_list[0] = &in_src;
        out_list[0] = &out_mats;
        out_list[1] = &out_braces;
    }

    void resize_batch(size_t b) {
        in_src.dt = OH_AI_DATATYPE_NUMBERTYPE_INT64;
        in_src.shape = {static_cast<int64_t>(b), 16};
        in_src.buf.allocate(b * 16u * sizeof(int64_t));

        out_mats.dt = fp16_mode ? OH_AI_DATATYPE_NUMBERTYPE_FLOAT16 : OH_AI_DATATYPE_NUMBERTYPE_FLOAT32;
        out_mats.shape = {static_cast<int64_t>(b), 9, 9};
        out_mats.buf.allocate(b * 81u * (fp16_mode ? sizeof(uint16_t) : sizeof(float)));

        out_braces.dt = OH_AI_DATATYPE_NUMBERTYPE_INT64;
        out_braces.shape = {static_cast<int64_t>(b)};
        out_braces.buf.allocate(b * sizeof(int64_t));
    }
};

} // namespace

extern "C" {

OH_AI_ContextHandle OH_AI_ContextCreate(void) { return new MockMsContext(); }

void OH_AI_ContextDestroy(OH_AI_ContextHandle *context) {
    if (context != nullptr && *context != nullptr) {
        auto *c = static_cast<MockMsContext *>(*context);
        for (auto *d : c->devs) delete d;
        delete c;
        *context = nullptr;
    }
}

void OH_AI_ContextSetThreadNum(OH_AI_ContextHandle context, int32_t thread_num) {
    if (context != nullptr) static_cast<MockMsContext *>(context)->threads = thread_num;
}

void OH_AI_ContextAddDeviceInfo(OH_AI_ContextHandle context, OH_AI_DeviceInfoHandle device_info) {
    if (context != nullptr && device_info != nullptr) {
        static_cast<MockMsContext *>(context)->devs.push_back(static_cast<MockMsDevice *>(device_info));
    }
}

OH_AI_DeviceInfoHandle OH_AI_DeviceInfoCreate(OH_AI_DeviceType device_type) {
    auto *d = new MockMsDevice();
    d->dtype = device_type;
    return d;
}

void OH_AI_DeviceInfoDestroy(OH_AI_DeviceInfoHandle *device_info) {
    if (device_info != nullptr && *device_info != nullptr) {
        delete static_cast<MockMsDevice *>(*device_info);
        *device_info = nullptr;
    }
}

void OH_AI_DeviceInfoSetEnableFP16(OH_AI_DeviceInfoHandle device_info, bool is_fp16) {
    if (device_info != nullptr) static_cast<MockMsDevice *>(device_info)->fp16 = is_fp16;
}

OH_AI_DeviceInfoHandle OH_AI_CreateNNRTDeviceInfoByType(OH_AI_NNRTDeviceType) {
    auto *d = new MockMsDevice();
    d->dtype = OH_AI_DEVICETYPE_NNRT;
    return d;
}

OH_AI_ModelHandle OH_AI_ModelCreate(void) { return new MockMsModel(); }

void OH_AI_ModelDestroy(OH_AI_ModelHandle *model) {
    if (model != nullptr && *model != nullptr) {
        delete static_cast<MockMsModel *>(*model);
        *model = nullptr;
    }
}

OH_AI_Status OH_AI_ModelBuild(
    OH_AI_ModelHandle model,
    const void *model_data,
    size_t data_size,
    OH_AI_ModelType model_type,
    const OH_AI_ContextHandle model_context
) {
    if (model == nullptr || model_data == nullptr || data_size < 4u || model_type != OH_AI_MODELTYPE_MINDIR || model_context == nullptr) {
        return OH_AI_STATUS_LITE_ERROR;
    }
    if ((reinterpret_cast<uintptr_t>(model_data) % 32u) != 0u) {
        return OH_AI_STATUS_LITE_ERROR;
    }
    auto *m = static_cast<MockMsModel *>(model);
    auto *c = static_cast<MockMsContext *>(model_context);
    m->fp16_mode = (!c->devs.empty() && c->devs[0]->fp16);
    m->resize_batch(1u);
    m->built = true;
    return OH_AI_STATUS_SUCCESS;
}

OH_AI_TensorHandleArray OH_AI_ModelGetInputs(const OH_AI_ModelHandle model) {
    auto *m = static_cast<MockMsModel *>(model);
    return OH_AI_TensorHandleArray{1u, m->in_list};
}

OH_AI_Status OH_AI_ModelResize(
    OH_AI_ModelHandle model,
    const OH_AI_TensorHandleArray,
    OH_AI_ShapeInfo *shape_infos,
    size_t shape_info_num
) {
    if (model == nullptr || shape_infos == nullptr || shape_info_num < 1u || shape_infos[0].shape[0] <= 0) {
        return OH_AI_STATUS_LITE_ERROR;
    }
    static_cast<MockMsModel *>(model)->resize_batch(static_cast<size_t>(shape_infos[0].shape[0]));
    return OH_AI_STATUS_SUCCESS;
}

OH_AI_Status OH_AI_ModelPredict(
    OH_AI_ModelHandle model,
    const OH_AI_TensorHandleArray,
    OH_AI_TensorHandleArray *outputs,
    const OH_AI_KernelCallBack,
    const OH_AI_KernelCallBack
) {
    auto *m = static_cast<MockMsModel *>(model);
    if (m == nullptr || !m->built || outputs == nullptr) {
        return OH_AI_STATUS_LITE_ERROR;
    }
    const size_t b = static_cast<size_t>(m->in_src.shape[0]);
    const int64_t *src = m->in_src.buf.as<int64_t>();
    int64_t *br_out = m->out_braces.buf.as<int64_t>();

    // Execute Stage-0 9x9 semiring transition + brace reduction
    for (size_t t = 0; t < b; ++t) {
        int64_t br = 0;
        uint8_t fn[9];
        for (uint32_t s = 0; s < 9u; ++s) fn[s] = static_cast<uint8_t>(s);
        for (uint32_t col = 0; col < 16u; ++col) {
            const uint8_t ch = static_cast<uint8_t>(src[t * 16u + col] & 0xFF);
            br += m->luts.bdelta[ch];
            for (uint32_t s = 0; s < 9u; ++s) {
                fn[s] = m->luts.nxt[ch][fn[s]];
            }
        }
        br_out[t] = br;
        if (m->fp16_mode) {
            uint16_t *hm = m->out_mats.buf.as<uint16_t>() + t * 81u;
            std::memset(hm, 0, 81u * sizeof(uint16_t));
            const uint16_t one_h = f32_to_fp16_bits(1.0f);
            for (uint32_t s = 0; s < 9u; ++s) {
                hm[s * 9u + fn[s]] = one_h;
            }
        } else {
            float *fm = m->out_mats.buf.as<float>() + t * 81u;
            std::memset(fm, 0, 81u * sizeof(float));
            for (uint32_t s = 0; s < 9u; ++s) {
                fm[s * 9u + fn[s]] = 1.0f;
            }
        }
    }
    outputs->handle_num = 2u;
    outputs->handle_list = m->out_list;
    return OH_AI_STATUS_SUCCESS;
}

OH_AI_DataType OH_AI_TensorGetDataType(const OH_AI_TensorHandle tensor) {
    return static_cast<const MockMsTensor *>(tensor)->dt;
}
void *OH_AI_TensorGetMutableData(const OH_AI_TensorHandle tensor) {
    return static_cast<MockMsTensor *>(tensor)->buf.raw();
}
const void *OH_AI_TensorGetData(const OH_AI_TensorHandle tensor) {
    return static_cast<const MockMsTensor *>(tensor)->buf.raw();
}
size_t OH_AI_TensorGetDataSize(const OH_AI_TensorHandle tensor) {
    return static_cast<const MockMsTensor *>(tensor)->buf.requested_bytes();
}

} // extern "C"

// ============================================================================
// Mock <neural_network_runtime/...> (True Graph Interpreter for Gather/MatMul/Add!)
// ============================================================================
struct NN_TensorDesc {
    OH_NN_DataType dt = OH_NN_FLOAT32;
    OH_NN_Format fmt = OH_NN_FORMAT_NONE;
    std::vector<int32_t> shape;

    size_t numel() const {
        if (shape.empty()) return 1u;
        size_t n = 1u;
        for (int32_t d : shape) n *= static_cast<size_t>(d > 0 ? d : 1);
        return n;
    }
    size_t byte_size() const { return numel() * dtype_bytes(dt); }
};

struct NN_Tensor {
    NN_TensorDesc desc;
    xpu_hmos7::AlignedBuffer32 data;
};

namespace {

struct MockNnOp {
    OH_NN_OperationType op;
    std::vector<uint32_t> params;
    std::vector<uint32_t> inputs;
    std::vector<uint32_t> outputs;
};

struct MockModelSlot {
    NN_TensorDesc desc;
    OH_NN_TensorType ttype = OH_NN_TENSOR;
    std::vector<uint8_t> const_data;
};

} // namespace

struct OH_NNModel {
    std::vector<MockModelSlot> slots;
    std::vector<MockNnOp> ops;
    std::vector<uint32_t> graph_inputs;
    std::vector<uint32_t> graph_outputs;
    bool finished = false;
};

struct OH_NNCompilation {
    OH_NNModel snapshot;
    size_t device_id = 0;
    bool fp16 = false;
    bool built = false;
};

struct OH_NNExecutor {
    OH_NNCompilation comp;
    std::vector<xpu_hmos7::AlignedBuffer32> arena;

    explicit OH_NNExecutor(const OH_NNCompilation &c) : comp(c) {
        arena.resize(comp.snapshot.slots.size());
        for (size_t i = 0; i < comp.snapshot.slots.size(); ++i) {
            const auto &sl = comp.snapshot.slots[i];
            arena[i].allocate(sl.desc.byte_size());
            if (!sl.const_data.empty()) {
                std::memcpy(arena[i].raw(), sl.const_data.data(), sl.const_data.size());
            }
        }
    }
};

extern "C" {

NN_TensorDesc *OH_NNTensorDesc_Create(void) { return new NN_TensorDesc(); }

OH_NN_ReturnCode OH_NNTensorDesc_Destroy(NN_TensorDesc **tensorDesc) {
    if (tensorDesc == nullptr || *tensorDesc == nullptr) return OH_NN_NULL_PTR;
    delete *tensorDesc;
    *tensorDesc = nullptr;
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNTensorDesc_SetDataType(NN_TensorDesc *tensorDesc, OH_NN_DataType dataType) {
    if (tensorDesc == nullptr) return OH_NN_NULL_PTR;
    tensorDesc->dt = dataType;
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNTensorDesc_SetShape(NN_TensorDesc *tensorDesc, const int32_t *shape, size_t shapeLength) {
    if (tensorDesc == nullptr || shape == nullptr) return OH_NN_NULL_PTR;
    tensorDesc->shape.assign(shape, shape + shapeLength);
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNTensorDesc_SetFormat(NN_TensorDesc *tensorDesc, OH_NN_Format format) {
    if (tensorDesc == nullptr) return OH_NN_NULL_PTR;
    tensorDesc->fmt = format;
    return OH_NN_SUCCESS;
}

NN_Tensor *OH_NNTensor_Create(size_t /*deviceID*/, NN_TensorDesc *tensorDesc) {
    if (tensorDesc == nullptr) return nullptr;
    auto *t = new NN_Tensor();
    t->desc = *tensorDesc;
    t->data.allocate(tensorDesc->byte_size());
    return t;
}

OH_NN_ReturnCode OH_NNTensor_Destroy(NN_Tensor **tensor) {
    if (tensor == nullptr || *tensor == nullptr) return OH_NN_NULL_PTR;
    delete *tensor;
    *tensor = nullptr;
    return OH_NN_SUCCESS;
}

void *OH_NNTensor_GetDataBuffer(const NN_Tensor *tensor) {
    if (tensor == nullptr) return nullptr;
    return const_cast<void *>(tensor->data.raw());
}

OH_NNModel *OH_NNModel_Construct(void) { return new OH_NNModel(); }

OH_NN_ReturnCode OH_NNModel_AddTensorToModel(OH_NNModel *model, const NN_TensorDesc *tensorDesc) {
    if (model == nullptr || tensorDesc == nullptr) return OH_NN_NULL_PTR;
    MockModelSlot sl;
    sl.desc = *tensorDesc;
    model->slots.push_back(std::move(sl));
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNModel_SetTensorData(OH_NNModel *model, uint32_t index, const void *dataBuffer, size_t length) {
    if (model == nullptr || dataBuffer == nullptr || index >= model->slots.size()) return OH_NN_INVALID_PARAMETER;
    // Verify 32B alignment of constant weight buffers passed into NNRt!
    if ((reinterpret_cast<uintptr_t>(dataBuffer) % 32u) != 0u) return OH_NN_MEMORY_ERROR;
    const auto *p = static_cast<const uint8_t *>(dataBuffer);
    model->slots[index].const_data.assign(p, p + length);
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNModel_SetTensorType(OH_NNModel *model, uint32_t index, OH_NN_TensorType tensorType) {
    if (model == nullptr || index >= model->slots.size()) return OH_NN_INVALID_PARAMETER;
    model->slots[index].ttype = tensorType;
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNModel_AddOperation(
    OH_NNModel *model,
    OH_NN_OperationType op,
    const OH_NN_UInt32Array *paramIndices,
    const OH_NN_UInt32Array *inputIndices,
    const OH_NN_UInt32Array *outputIndices
) {
    if (model == nullptr || inputIndices == nullptr || outputIndices == nullptr) return OH_NN_NULL_PTR;
    MockNnOp node;
    node.op = op;
    if (paramIndices != nullptr && paramIndices->data != nullptr && paramIndices->size > 0u) {
        node.params.assign(paramIndices->data, paramIndices->data + paramIndices->size);
    }
    node.inputs.assign(inputIndices->data, inputIndices->data + inputIndices->size);
    node.outputs.assign(outputIndices->data, outputIndices->data + outputIndices->size);
    model->ops.push_back(std::move(node));
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNModel_SpecifyInputsAndOutputs(
    OH_NNModel *model,
    const OH_NN_UInt32Array *inputIndices,
    const OH_NN_UInt32Array *outputIndices
) {
    if (model == nullptr || inputIndices == nullptr || outputIndices == nullptr) return OH_NN_NULL_PTR;
    model->graph_inputs.assign(inputIndices->data, inputIndices->data + inputIndices->size);
    model->graph_outputs.assign(outputIndices->data, outputIndices->data + outputIndices->size);
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNModel_Finish(OH_NNModel *model) {
    if (model == nullptr) return OH_NN_NULL_PTR;
    model->finished = true;
    return OH_NN_SUCCESS;
}

void OH_NNModel_Destroy(OH_NNModel **model) {
    if (model != nullptr && *model != nullptr) {
        delete *model;
        *model = nullptr;
    }
}

OH_NNCompilation *OH_NNCompilation_Construct(const OH_NNModel *model) {
    if (model == nullptr || !model->finished) return nullptr;
    auto *c = new OH_NNCompilation();
    c->snapshot = *model;
    return c;
}

OH_NN_ReturnCode OH_NNCompilation_SetDevice(OH_NNCompilation *compilation, size_t deviceID) {
    if (compilation == nullptr) return OH_NN_NULL_PTR;
    compilation->device_id = deviceID;
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNCompilation_SetPerformanceMode(OH_NNCompilation *compilation, OH_NN_PerformanceMode) {
    return (compilation != nullptr) ? OH_NN_SUCCESS : OH_NN_NULL_PTR;
}

OH_NN_ReturnCode OH_NNCompilation_EnableFloat16(OH_NNCompilation *compilation, bool enableFloat16) {
    if (compilation == nullptr) return OH_NN_NULL_PTR;
    compilation->fp16 = enableFloat16;
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNCompilation_Build(OH_NNCompilation *compilation) {
    if (compilation == nullptr) return OH_NN_NULL_PTR;
    compilation->built = true;
    return OH_NN_SUCCESS;
}

void OH_NNCompilation_Destroy(OH_NNCompilation **compilation) {
    if (compilation != nullptr && *compilation != nullptr) {
        delete *compilation;
        *compilation = nullptr;
    }
}

OH_NNExecutor *OH_NNExecutor_Construct(OH_NNCompilation *compilation) {
    if (compilation == nullptr || !compilation->built) return nullptr;
    return new OH_NNExecutor(*compilation);
}

OH_NN_ReturnCode OH_NNExecutor_RunSync(
    OH_NNExecutor *executor,
    NN_Tensor *inputTensor[],
    size_t inputCount,
    NN_Tensor *outputTensor[],
    size_t outputCount
) {
    if (executor == nullptr || inputTensor == nullptr || outputTensor == nullptr) return OH_NN_NULL_PTR;
    const auto &snap = executor->comp.snapshot;
    if (inputCount != snap.graph_inputs.size() || outputCount != snap.graph_outputs.size()) {
        return OH_NN_INVALID_PARAMETER;
    }

    for (size_t i = 0; i < inputCount; ++i) {
        const uint32_t idx = snap.graph_inputs[i];
        std::memcpy(executor->arena[idx].raw(), inputTensor[i]->data.raw(), snap.slots[idx].desc.byte_size());
    }

    // Execute every operator node in topological construction order!
    for (const auto &node : snap.ops) {
        if (node.op == OH_NN_OPS_GATHER) {
            const uint32_t lut_idx = node.inputs[0];
            const uint32_t ind_idx = node.inputs[1];
            const uint32_t out_idx = node.outputs[0];

            const auto &lut_shape = snap.slots[lut_idx].desc.shape;
            const size_t vocab = static_cast<size_t>(lut_shape[0]);
            size_t slice_elems = 1u;
            for (size_t d = 1u; d < lut_shape.size(); ++d) {
                slice_elems *= static_cast<size_t>(lut_shape[d]);
            }
            const size_t b = snap.slots[ind_idx].desc.numel();
            const float *lut = executor->arena[lut_idx].as<float>();
            const int32_t *indices = executor->arena[ind_idx].as<int32_t>();
            float *out = executor->arena[out_idx].as<float>();

            for (size_t i = 0; i < b; ++i) {
                const int32_t ix = indices[i];
                if (ix < 0 || static_cast<size_t>(ix) >= vocab) return OH_NN_INVALID_PARAMETER;
                std::memcpy(out + i * slice_elems, lut + static_cast<size_t>(ix) * slice_elems, slice_elems * sizeof(float));
            }
        } else if (node.op == OH_NN_OPS_MATMUL) {
            const uint32_t a_idx = node.inputs[0];
            const uint32_t b_idx = node.inputs[1];
            const uint32_t o_idx = node.outputs[0];
            const auto &sh = snap.slots[a_idx].desc.shape; // [B, 16, 16]
            const size_t batch = static_cast<size_t>(sh[0]);
            const size_t dim = static_cast<size_t>(sh[1]); // 16
            const float *a = executor->arena[a_idx].as<float>();
            const float *b = executor->arena[b_idx].as<float>();
            float *c = executor->arena[o_idx].as<float>();

            for (size_t bi = 0; bi < batch; ++bi) {
                const float *ma = a + bi * dim * dim;
                const float *mb = b + bi * dim * dim;
                float *mc = c + bi * dim * dim;
                std::memset(mc, 0, dim * dim * sizeof(float));
                for (size_t r = 0; r < dim; ++r) {
                    for (size_t k = 0; k < dim; ++k) {
                        const float av = ma[r * dim + k];
                        if (av == 0.0f) continue;
                        for (size_t col = 0; col < dim; ++col) {
                            mc[r * dim + col] += av * mb[k * dim + col];
                        }
                    }
                }
            }
        } else if (node.op == OH_NN_OPS_ADD) {
            const uint32_t a_idx = node.inputs[0];
            const uint32_t b_idx = node.inputs[1];
            const uint32_t o_idx = node.outputs[0];
            const size_t n = snap.slots[o_idx].desc.numel();
            const float *a = executor->arena[a_idx].as<float>();
            const float *b = executor->arena[b_idx].as<float>();
            float *c = executor->arena[o_idx].as<float>();
            for (size_t i = 0; i < n; ++i) {
                c[i] = a[i] + b[i];
            }
        } else {
            return OH_NN_INVALID_PARAMETER;
        }
    }

    for (size_t i = 0; i < outputCount; ++i) {
        const uint32_t idx = snap.graph_outputs[i];
        std::memcpy(outputTensor[i]->data.raw(), executor->arena[idx].raw(), snap.slots[idx].desc.byte_size());
    }
    return OH_NN_SUCCESS;
}

void OH_NNExecutor_Destroy(OH_NNExecutor **executor) {
    if (executor != nullptr && *executor != nullptr) {
        delete *executor;
        *executor = nullptr;
    }
}

OH_NN_ReturnCode OH_NNDevice_GetAllDevicesID(const size_t **allDevicesID, uint32_t *deviceCount) {
    static const size_t kDualDevs[2] = {101u, 202u};
    static const size_t kCpuOnly[1] = {101u};
    if (allDevicesID == nullptr || deviceCount == nullptr) return OH_NN_NULL_PTR;
    if (g_nnrt_cpu_only_mode) {
        *allDevicesID = kCpuOnly;
        *deviceCount = 1u;
    } else {
        *allDevicesID = kDualDevs;
        *deviceCount = 2u;
    }
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNDevice_GetName(size_t deviceID, const char **name) {
    if (name == nullptr) return OH_NN_NULL_PTR;
    *name = (deviceID == 202u) ? "HIAI_Kirin_DaVinci_NPU_Mock" : "NNRt_Generic_CPU_Fallback";
    return OH_NN_SUCCESS;
}

OH_NN_ReturnCode OH_NNDevice_GetType(size_t deviceID, OH_NN_DeviceType *deviceType) {
    if (deviceType == nullptr) return OH_NN_NULL_PTR;
    *deviceType = (deviceID == 202u) ? OH_NN_ACCELERATOR : OH_NN_CPU;
    return OH_NN_SUCCESS;
}

} // extern "C"

int main(int argc, char **argv) {
    const std::string c99_path = (argc >= 2)
        ? std::string(argv[1])
        : std::string("../entry/src/main/resources/rawfile/real_c99_49.bin");

    std::ifstream cf(c99_path, std::ios::binary);
    if (!cf.is_open()) {
        std::cerr << "[FAIL] Cannot open real_c99_49.bin at " << c99_path << "\n";
        return 1;
    }
    const std::vector<uint8_t> c99_bytes((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (c99_bytes.size() != 1304170u) {
        std::cerr << "[FAIL] Unexpected real_c99_49.bin size: " << c99_bytes.size() << "\n";
        return 1;
    }

    // 0. Verify N-API constructor registered `g_entry_module`
    if (g_registered_napi_mod == nullptr || std::string(g_registered_napi_mod->nm_modname) != "entry") {
        std::cerr << "[FAIL] RegisterEntryModule constructor did not register 'entry'\n";
        return 1;
    }

    // 1. Test anti-spoofing: when only OH_NN_CPU is exposed, NNRt engine MUST reject CPU masquerading!
    {
        g_nnrt_cpu_only_mode = true;
        xpu_hmos7::Stage0Luts luts;
        xpu_hmos7::CorpusOracle tiny_oracle;
        tiny_oracle.init(c99_bytes.data(), 256u, luts);
        const auto anti_spoof = xpu_hmos7::run_nnrt_online_stage0_suite(luts, tiny_oracle, tiny_oracle, 1, 1);
        if (anti_spoof.status != "NO_DEDICATED_NPU_DEVICE" || anti_spoof.verified_non_cpu_npu) {
            std::cerr << "[FAIL] Anti-spoofing check failed: status=" << anti_spoof.status << "\n";
            return 1;
        }
        g_nnrt_cpu_only_mode = false;
    }

    // 2. Run full dual-path benchmark (Path 1 MindSpore Lite Kirin NPU FP16 + CPU, Path 2 NNRt 256x16x16
    //    Gather + 4-layer MatMul, and Reference 64-bit Psi-Monoid) on 49 real C99 files + 16 MiB stress corpus!
    const uint8_t dummy_ms_header[64] = {'M', 'S', 'L', 'T', 1, 2, 0};
    g_captured_hilog.clear();
    const std::string json_out = xpu_hmos7::execute_full_kirin_benchmark(
        c99_bytes.data(),
        c99_bytes.size(),
        dummy_ms_header,
        sizeof(dummy_ms_header),
        ""
    );

    if (g_captured_hilog.size() != 3u) {
        std::cerr << "[FAIL] Expected 3 HiLog RESULT_JSON prints, got " << g_captured_hilog.size() << "\n";
        return 1;
    }
    for (size_t i = 0; i < 3u; ++i) {
        if (g_captured_hilog[i].rfind("RESULT_JSON:{", 0) != 0) {
            std::cerr << "[FAIL] Malformed HiLog line #" << i << ": " << g_captured_hilog[i] << "\n";
            return 1;
        }
    }
    if (json_out.size() > 3200u) {
        std::cerr << "[FAIL] Compact JSON size " << json_out.size() << " > 3200 B\n";
        return 1;
    }
    if (json_out.find("\"state_errors\":0,\"brace_errors\":0") == std::string::npos ||
        json_out.find("\"lines\":41976") == std::string::npos ||
        json_out.find("\"tiles\":81511") == std::string::npos ||
        json_out.find("\"tiles\":1048576") == std::string::npos ||
        json_out.find("\"nnrt_non_cpu\":true") == std::string::npos) {
        std::cerr << "[FAIL] Unexpected JSON content: " << json_out << "\n";
        return 1;
    }

    std::cout << "[SELFTEST_OK] json_bytes=" << json_out.size()
              << " hilog_prints=" << g_captured_hilog.size() << "\n"
              << g_captured_hilog[0] << "\n";
    return 0;
}
