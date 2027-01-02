// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <mindspore/types.h> matching official OpenHarmony MindSpore Lite C API.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum OH_AI_ModelType {
    OH_AI_MODELTYPE_MINDIR = 0,
    OH_AI_MODELTYPE_INVALID = 0xFFFFFFFF
} OH_AI_ModelType;

typedef enum OH_AI_DeviceType {
    OH_AI_DEVICETYPE_CPU = 0,
    OH_AI_DEVICETYPE_GPU = 1,
    OH_AI_DEVICETYPE_KIRIN_NPU = 2,
    OH_AI_DEVICETYPE_NNRT = 60,
    OH_AI_DEVICETYPE_INVALID = 100
} OH_AI_DeviceType;

typedef enum OH_AI_NNRTDeviceType {
    OH_AI_NNRTDEVICE_OTHERS = 0,
    OH_AI_NNRTDEVICE_CPU = 1,
    OH_AI_NNRTDEVICE_GPU = 2,
    OH_AI_NNRTDEVICE_ACCELERATOR = 3
} OH_AI_NNRTDeviceType;

#ifdef __cplusplus
}
#endif
