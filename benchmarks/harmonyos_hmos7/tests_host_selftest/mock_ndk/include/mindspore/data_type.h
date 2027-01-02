// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <mindspore/data_type.h>.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef enum OH_AI_DataType {
    OH_AI_DATATYPE_UNKNOWN = 0,
    OH_AI_DATATYPE_NUMBERTYPE_BOOL = 30,
    OH_AI_DATATYPE_NUMBERTYPE_INT8 = 32,
    OH_AI_DATATYPE_NUMBERTYPE_INT16 = 33,
    OH_AI_DATATYPE_NUMBERTYPE_INT32 = 34,
    OH_AI_DATATYPE_NUMBERTYPE_INT64 = 35,
    OH_AI_DATATYPE_NUMBERTYPE_UINT8 = 37,
    OH_AI_DATATYPE_NUMBERTYPE_FLOAT16 = 42,
    OH_AI_DATATYPE_NUMBERTYPE_FLOAT32 = 43,
    OH_AI_DATATYPE_NUMBERTYPE_FLOAT64 = 44
} OH_AI_DataType;

#ifdef __cplusplus
}
#endif
