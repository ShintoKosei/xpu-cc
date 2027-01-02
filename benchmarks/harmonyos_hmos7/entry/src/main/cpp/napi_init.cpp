// SPDX-License-Identifier: Apache-2.0
// N-API module entry (`libentry.so`) exposing `runKirinBenchmark` to ArkTS `@ohos.taskpool`.
// Supports both Sendable `(c99ArrayBuffer, msModelArrayBuffer, filesDirString)` from `@Concurrent`
// TaskPool workers and `(jsResourceManager, filesDirString)` via `<rawfile/raw_file_manager.h>`.

#include <napi/native_api.h>
#include <rawfile/raw_file_manager.h>

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "bench_runner.h"

namespace {

bool read_rawfile_bytes(
    const NativeResourceManager *mgr,
    const char *name,
    std::vector<uint8_t> &out
) {
    if (mgr == nullptr || name == nullptr) {
        return false;
    }
    RawFile *rf = OH_ResourceManager_OpenRawFile(mgr, name);
    if (rf == nullptr) {
        return false;
    }
    const long sz = OH_ResourceManager_GetRawFileSize(rf);
    if (sz <= 0) {
        OH_ResourceManager_CloseRawFile(rf);
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    const int n_read = OH_ResourceManager_ReadRawFile(rf, out.data(), out.size());
    OH_ResourceManager_CloseRawFile(rf);
    return n_read == static_cast<int>(sz);
}

std::string get_napi_string(napi_env env, napi_value val) {
    size_t len = 0;
    if (napi_get_value_string_utf8(env, val, nullptr, 0, &len) != napi_ok || len == 0u) {
        return "";
    }
    std::string s(len, '\0');
    size_t written = 0;
    (void)napi_get_value_string_utf8(env, val, &s[0], len + 1u, &written);
    s.resize(written);
    return s;
}

napi_value RunKirinBenchmark(napi_env env, napi_callback_info info) {
    size_t argc = 3u;
    napi_value args[3]{};
    (void)napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    const uint8_t *c99_ptr = nullptr;
    size_t c99_len = 0u;
    const uint8_t *ms_ptr = nullptr;
    size_t ms_len = 0u;
    std::string files_dir;

    std::vector<uint8_t> c99_owned;
    std::vector<uint8_t> ms_owned;

    if (argc >= 1u) {
        bool is_ab0 = false;
        (void)napi_is_arraybuffer(env, args[0], &is_ab0);
        if (is_ab0) {
            void *data0 = nullptr;
            (void)napi_get_arraybuffer_info(env, args[0], &data0, &c99_len);
            c99_ptr = static_cast<const uint8_t *>(data0);

            if (argc >= 2u) {
                bool is_ab1 = false;
                (void)napi_is_arraybuffer(env, args[1], &is_ab1);
                if (is_ab1) {
                    void *data1 = nullptr;
                    (void)napi_get_arraybuffer_info(env, args[1], &data1, &ms_len);
                    ms_ptr = static_cast<const uint8_t *>(data1);
                } else {
                    files_dir = get_napi_string(env, args[1]);
                }
            }
            if (argc >= 3u) {
                files_dir = get_napi_string(env, args[2]);
            }
        } else {
            NativeResourceManager *mgr = OH_ResourceManager_InitNativeResourceManager(env, args[0]);
            if (mgr != nullptr) {
                if (read_rawfile_bytes(mgr, "real_c99_49.bin", c99_owned)) {
                    c99_ptr = c99_owned.data();
                    c99_len = c99_owned.size();
                }
                if (read_rawfile_bytes(mgr, "npu_dfa_16.ms", ms_owned)) {
                    ms_ptr = ms_owned.data();
                    ms_len = ms_owned.size();
                }
                OH_ResourceManager_ReleaseNativeResourceManager(mgr);
            }
            if (argc >= 2u) {
                files_dir = get_napi_string(env, args[1]);
            }
        }
    }

    const std::string json_res = xpu_hmos7::execute_full_kirin_benchmark(
        c99_ptr, c99_len, ms_ptr, ms_len, files_dir
    );

    napi_value out_val = nullptr;
    (void)napi_create_string_utf8(env, json_res.c_str(), json_res.size(), &out_val);
    return out_val;
}

EXTERN_C_START
static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        {"runKirinBenchmark", nullptr, RunKirinBenchmark, nullptr, nullptr, nullptr, napi_default, nullptr}
    };
    (void)napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
    return exports;
}
EXTERN_C_END

static napi_module g_entry_module = {
    1,
    0,
    nullptr,
    Init,
    "entry",
    nullptr,
    {0},
};

extern "C" __attribute__((constructor)) void RegisterEntryModule(void) {
    napi_module_register(&g_entry_module);
}

} // namespace
