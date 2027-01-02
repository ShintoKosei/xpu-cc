// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <mindspore/status.h>.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef enum OH_AI_Status {
    OH_AI_STATUS_SUCCESS = 0,
    OH_AI_STATUS_CORE_FAILED = -1,
    OH_AI_STATUS_LITE_ERROR = -2
} OH_AI_Status;

#ifdef __cplusplus
}
#endif
