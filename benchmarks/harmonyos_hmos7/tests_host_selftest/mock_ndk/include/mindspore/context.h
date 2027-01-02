// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <mindspore/context.h>.
#pragma once

#include <mindspore/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *OH_AI_ContextHandle;
typedef void *OH_AI_DeviceInfoHandle;

OH_AI_ContextHandle OH_AI_ContextCreate(void);
void OH_AI_ContextDestroy(OH_AI_ContextHandle *context);
void OH_AI_ContextSetThreadNum(OH_AI_ContextHandle context, int32_t thread_num);
void OH_AI_ContextAddDeviceInfo(OH_AI_ContextHandle context, OH_AI_DeviceInfoHandle device_info);

OH_AI_DeviceInfoHandle OH_AI_DeviceInfoCreate(OH_AI_DeviceType device_type);
void OH_AI_DeviceInfoDestroy(OH_AI_DeviceInfoHandle *device_info);
void OH_AI_DeviceInfoSetEnableFP16(OH_AI_DeviceInfoHandle device_info, bool is_fp16);
OH_AI_DeviceInfoHandle OH_AI_CreateNNRTDeviceInfoByType(OH_AI_NNRTDeviceType type);

#ifdef __cplusplus
}
#endif
