// SPDX-License-Identifier: Apache-2.0
// Minimal clean-room mock <hilog/log.h> for host C++17 compilation & functional self-test.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LOG_TYPE_MIN = 0,
    LOG_APP = 0,
    LOG_CORE = 3,
    LOG_TYPE_MAX
} LogType;

typedef enum {
    LOG_LEVEL_MIN = 0,
    LOG_DEBUG = 3,
    LOG_INFO = 4,
    LOG_WARN = 5,
    LOG_ERROR = 6,
    LOG_FATAL = 7,
    LOG_LEVEL_MAX
} LogLevel;

int OH_LOG_Print(LogType type, LogLevel level, unsigned int domain, const char *tag, const char *fmt, ...);

#ifdef __cplusplus
}
#endif
