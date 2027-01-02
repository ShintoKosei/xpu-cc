// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <rawfile/raw_file_manager.h> for host C++17 compilation & self-test.
#pragma once

#include <napi/native_api.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NativeResourceManager NativeResourceManager;
typedef struct RawFile RawFile;

NativeResourceManager *OH_ResourceManager_InitNativeResourceManager(napi_env env, napi_value jsResMgr);
void OH_ResourceManager_ReleaseNativeResourceManager(NativeResourceManager *resMgr);
RawFile *OH_ResourceManager_OpenRawFile(const NativeResourceManager *mgr, const char *fileName);
long OH_ResourceManager_GetRawFileSize(RawFile *rawFile);
int OH_ResourceManager_ReadRawFile(const RawFile *rawFile, void *buf, size_t length);
void OH_ResourceManager_CloseRawFile(RawFile *rawFile);

#ifdef __cplusplus
}
#endif
