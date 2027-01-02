// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <deviceinfo.h> for host C++17 compilation & functional self-test.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

const char *OH_GetMarketName(void);
const char *OH_GetProductModel(void);
const char *OH_GetOSFullName(void);
const char *OH_GetHardwareModel(void);

#ifdef __cplusplus
}
#endif
