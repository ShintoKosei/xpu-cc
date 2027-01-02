// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <mindspore/model.h>.
#pragma once

#include <mindspore/context.h>
#include <mindspore/status.h>
#include <mindspore/tensor.h>
#include <mindspore/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *OH_AI_ModelHandle;
typedef bool (*OH_AI_KernelCallBack)(const OH_AI_TensorHandleArray inputs, const OH_AI_TensorHandleArray outputs, const void *kernel_info);

OH_AI_ModelHandle OH_AI_ModelCreate(void);
void OH_AI_ModelDestroy(OH_AI_ModelHandle *model);
OH_AI_Status OH_AI_ModelBuild(
    OH_AI_ModelHandle model,
    const void *model_data,
    size_t data_size,
    OH_AI_ModelType model_type,
    const OH_AI_ContextHandle model_context
);
OH_AI_Status OH_AI_ModelResize(
    OH_AI_ModelHandle model,
    const OH_AI_TensorHandleArray inputs,
    OH_AI_ShapeInfo *shape_infos,
    size_t shape_info_num
);
OH_AI_Status OH_AI_ModelPredict(
    OH_AI_ModelHandle model,
    const OH_AI_TensorHandleArray inputs,
    OH_AI_TensorHandleArray *outputs,
    const OH_AI_KernelCallBack before,
    const OH_AI_KernelCallBack after
);
OH_AI_TensorHandleArray OH_AI_ModelGetInputs(const OH_AI_ModelHandle model);

#ifdef __cplusplus
}
#endif
