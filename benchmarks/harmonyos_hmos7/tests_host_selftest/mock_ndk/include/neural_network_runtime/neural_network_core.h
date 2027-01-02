// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <neural_network_runtime/neural_network_core.h>.
#pragma once

#include <neural_network_runtime/neural_network_runtime_type.h>

#ifdef __cplusplus
extern "C" {
#endif

NN_TensorDesc *OH_NNTensorDesc_Create(void);
OH_NN_ReturnCode OH_NNTensorDesc_Destroy(NN_TensorDesc **tensorDesc);
OH_NN_ReturnCode OH_NNTensorDesc_SetDataType(NN_TensorDesc *tensorDesc, OH_NN_DataType dataType);
OH_NN_ReturnCode OH_NNTensorDesc_SetShape(NN_TensorDesc *tensorDesc, const int32_t *shape, size_t shapeLength);
OH_NN_ReturnCode OH_NNTensorDesc_SetFormat(NN_TensorDesc *tensorDesc, OH_NN_Format format);

NN_Tensor *OH_NNTensor_Create(size_t deviceID, NN_TensorDesc *tensorDesc);
OH_NN_ReturnCode OH_NNTensor_Destroy(NN_Tensor **tensor);
void *OH_NNTensor_GetDataBuffer(const NN_Tensor *tensor);

OH_NNCompilation *OH_NNCompilation_Construct(const OH_NNModel *model);
OH_NN_ReturnCode OH_NNCompilation_SetDevice(OH_NNCompilation *compilation, size_t deviceID);
OH_NN_ReturnCode OH_NNCompilation_SetPerformanceMode(OH_NNCompilation *compilation, OH_NN_PerformanceMode performanceMode);
OH_NN_ReturnCode OH_NNCompilation_EnableFloat16(OH_NNCompilation *compilation, bool enableFloat16);
OH_NN_ReturnCode OH_NNCompilation_Build(OH_NNCompilation *compilation);
void OH_NNCompilation_Destroy(OH_NNCompilation **compilation);

OH_NNExecutor *OH_NNExecutor_Construct(OH_NNCompilation *compilation);
OH_NN_ReturnCode OH_NNExecutor_RunSync(
    OH_NNExecutor *executor,
    NN_Tensor *inputTensor[],
    size_t inputCount,
    NN_Tensor *outputTensor[],
    size_t outputCount
);
void OH_NNExecutor_Destroy(OH_NNExecutor **executor);

OH_NN_ReturnCode OH_NNDevice_GetAllDevicesID(const size_t **allDevicesID, uint32_t *deviceCount);
OH_NN_ReturnCode OH_NNDevice_GetName(size_t deviceID, const char **name);
OH_NN_ReturnCode OH_NNDevice_GetType(size_t deviceID, OH_NN_DeviceType *deviceType);

#ifdef __cplusplus
}
#endif
