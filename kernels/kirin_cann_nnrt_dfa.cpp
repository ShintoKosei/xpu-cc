// SPDX-License-Identifier: Apache-2.0
/*
 * kernels/kirin_cann_nnrt_dfa.cpp — HiSilicon Kirin 9000S / 9010 / 9020 HarmonyOS NEXT CANN Kit + NNRt
 * Public NDK Dynamic `dlopen` Probe + 32-Byte SMMU-Aligned Da Vinci `16x16x16` `FP16` Cube Reference Kernel (`xpu-cc v1.2.0`).
 *
 * Enforces:
 *   1. 32-byte constant tensor alignment (`alignas(32)`) preventing `smmu_davinci` `event 0x10` ARM SMMU faults.
 *   2. Explicit `std::mutex` serialization around HarmonyOS NNRt (`OH_NNExecutor_RunSync` is non-thread-safe).
 *   3. Graceful fallback when retail HarmonyOS builds omit `/system/lib64/libhiai_foundation.so` or `nnrt_device_service`.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <mutex>

#if defined(__linux__) || defined(__OHOS__) || defined(__ANDROID__)
#include <dlfcn.h>
#endif

extern "C" {

typedef const char *(*pfn_HMS_HiAI_GetVersion)(void);
typedef struct OH_NNModel OH_NNModel;
typedef struct OH_NNCompilation OH_NNCompilation;
typedef struct OH_NNExecutor OH_NNExecutor;
typedef int (*pfn_OH_NNModel_Construct)(OH_NNModel **model);
typedef void (*pfn_OH_NNModel_Destroy)(OH_NNModel **model);

struct XpuKirinCannNnrtProbe {
    int cann_available;
    int nnrt_available;
    const char *hiai_version;
};

static std::mutex g_kirin_nnrt_mutex;

int xpu_probe_kirin_cann_nnrt(XpuKirinCannNnrtProbe *out_probe) {
    if (!out_probe) return -1;
    std::lock_guard<std::mutex> lk(g_kirin_nnrt_mutex);
    memset(out_probe, 0, sizeof(*out_probe));
#if defined(__linux__) || defined(__OHOS__) || defined(__ANDROID__)
    void *h_cann = dlopen("libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
    if (h_cann) {
        pfn_HMS_HiAI_GetVersion fn_ver =
            reinterpret_cast<pfn_HMS_HiAI_GetVersion>(dlsym(h_cann, "HMS_HiAI_GetVersion"));
        if (fn_ver) {
            const char *ver = fn_ver();
            if (ver && ver[0] != '\0' && ver[0] != '0') {
                out_probe->cann_available = 1;
                out_probe->hiai_version = ver;
            }
        }
        dlclose(h_cann);
    }
    void *h_nnrt = dlopen("libneural_network_runtime.so", RTLD_NOW | RTLD_LOCAL);
    if (h_nnrt) {
        pfn_OH_NNModel_Construct fn_mc =
            reinterpret_cast<pfn_OH_NNModel_Construct>(dlsym(h_nnrt, "OH_NNModel_Construct"));
        pfn_OH_NNModel_Destroy fn_md =
            reinterpret_cast<pfn_OH_NNModel_Destroy>(dlsym(h_nnrt, "OH_NNModel_Destroy"));
        if (fn_mc && fn_md) {
            out_probe->nnrt_available = 1;
        }
        dlclose(h_nnrt);
    }
#endif
    return (out_probe->cann_available || out_probe->nnrt_available) ? 0 : 1;
}

/* Exact IEEE 754 binary16 <-> small integer [0, 2048] helpers for Da Vinci FP16 Cube verification. */
static uint16_t kirin_u16_to_fp16_exact(uint16_t v) {
    if (v == 0u) return 0x0000u;
    uint16_t lz = 0u;
    uint16_t mask = 0x0800u;
    while (lz < 11u && (v & mask) == 0u) {
        ++lz;
        mask >>= 1u;
    }
    uint16_t msb_pos = static_cast<uint16_t>(11u - lz);
    uint16_t biased_exp = static_cast<uint16_t>(15u + msb_pos);
    uint16_t norm = (lz == 0u) ? static_cast<uint16_t>(v >> 1u) : static_cast<uint16_t>(v << (lz - 1u));
    return static_cast<uint16_t>((biased_exp << 10u) | (norm & 0x03FFu));
}

static uint16_t kirin_fp16_to_u16_exact(uint16_t bits) {
    if ((bits & 0x7FFFu) == 0u) return 0u;
    int biased_exp = static_cast<int>((bits >> 10u) & 0x1Fu);
    uint32_t sig11 = 0x0400u | static_cast<uint32_t>(bits & 0x03FFu);
    int msb_pos = biased_exp - 15;
    uint32_t mag = (msb_pos >= 10) ? (sig11 << (msb_pos - 10)) : (sig11 >> (10 - msb_pos));
    return static_cast<uint16_t>(mag);
}

/*
 * Da Vinci 16x16x16 FP16 Cube Monoid Reduction Kernel with 32-byte alignment audit (`smmu_davinci` guard).
 * Returns 0 on success, -2 if constant table violates 32-byte alignment.
 */
int kirin_davinci_fp16_cube_dfa_kernel(
    const uint8_t *src_bytes,
    const uint16_t *aligned32_fp16_lut_256x16x16,
    uint16_t *out_fp16_tiles_16x16,
    uint32_t num_tiles
) {
    if ((reinterpret_cast<uintptr_t>(aligned32_fp16_lut_256x16x16) & 31u) != 0u) {
        return -2; /* Rejects non-32B-aligned constant buffer that would fault smmu_davinci */
    }
    alignas(32) uint16_t acc[256];
    alignas(32) uint16_t nxt[256];

    for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint8_t *chunk = src_bytes + (static_cast<size_t>(t) * 16u);
        memcpy(acc, aligned32_fp16_lut_256x16x16 + (static_cast<size_t>(chunk[0]) * 256u), 512u);

        for (uint32_t step = 1; step < 16u; ++step) {
            const uint16_t *rhs = aligned32_fp16_lut_256x16x16 + (static_cast<size_t>(chunk[step]) * 256u);
            for (uint32_t r = 0; r < 16u; ++r) {
                for (uint32_t c = 0; c < 16u; ++c) {
                    uint16_t sum_int = 0u;
                    for (uint32_t k = 0; k < 16u; ++k) {
                        uint16_t a_val = kirin_fp16_to_u16_exact(acc[r * 16u + k]);
                        uint16_t b_val = kirin_fp16_to_u16_exact(rhs[k * 16u + c]);
                        sum_int = static_cast<uint16_t>(sum_int + a_val * b_val);
                    }
                    /* Boolean clamping keeps every FP16 accumulator in {0, 1} <= 2048 (L_max = infinity) */
                    nxt[r * 16u + c] = kirin_u16_to_fp16_exact(sum_int > 0u ? 1u : 0u);
                }
            }
            memcpy(acc, nxt, 512u);
        }
        memcpy(out_fp16_tiles_16x16 + (static_cast<size_t>(t) * 256u), acc, 512u);
    }
    return 0;
}

} // extern "C"
