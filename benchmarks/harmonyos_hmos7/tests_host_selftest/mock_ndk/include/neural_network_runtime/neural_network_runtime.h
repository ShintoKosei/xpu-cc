// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <neural_network_runtime/neural_network_runtime.h>.
#pragma once

#include <neural_network_runtime/neural_network_core.h>
#include <neural_network_runtime/neural_network_runtime_type.h>

#ifdef __cplusplus
extern "C" {
#endif

OH_NNModel *OH_NNModel_Construct(void);
OH_NN_ReturnCode OH_NNModel_AddTensorToModel(OH_NNModel *model, const NN_TensorDesc *tensorDesc);
OH_NN_ReturnCode OH_NNModel_SetTensorData(OH_NNModel *model, uint32_t index, const void *dataBuffer, size_t length);
OH_NN_ReturnCode OH_NNModel_SetTensorType(OH_NNModel *model, uint32_t index, OH_NN_TensorType tensorType);
OH_NN_ReturnCode OH_NNModel_AddOperation(
    OH_NNModel *model,
    OH_NN_OperationType op,
    const OH_NN_UInt32Array *paramIndices,
    const OH_NN_UInt32Array *inputIndices,
    const OH_NN_UInt32Array *outputIndices
);
OH_NN_ReturnCode OH_NNModel_SpecifyInputsAndOutputs(
    OH_NNModel *model,
    const OH_NN_UInt32Array *inputIndices,
    const OH_NN_UInt32Array *outputIndices
);
OH_NN_ReturnCode OH_NNModel_Finish(OH_NNModel *model);
void OH_NNModel_Destroy(OH_NNModel **model);

#ifdef __cplusplus
}
#endif
