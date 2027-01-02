// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <mindspore/tensor.h>.
#pragma once

#include <mindspore/data_type.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *OH_AI_TensorHandle;

typedef struct OH_AI_TensorHandleArray {
    size_t handle_num;
    OH_AI_TensorHandle *handle_list;
} OH_AI_TensorHandleArray;

#define OH_AI_MAX_SHAPE_NUM 32
typedef struct OH_AI_ShapeInfo {
    size_t shape_num;
    int64_t shape[OH_AI_MAX_SHAPE_NUM];
} OH_AI_ShapeInfo;

OH_AI_DataType OH_AI_TensorGetDataType(const OH_AI_TensorHandle tensor);
void *OH_AI_TensorGetMutableData(const OH_AI_TensorHandle tensor);
const void *OH_AI_TensorGetData(const OH_AI_TensorHandle tensor);
size_t OH_AI_TensorGetDataSize(const OH_AI_TensorHandle tensor);

#ifdef __cplusplus
}
#endif
