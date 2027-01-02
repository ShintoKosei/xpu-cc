// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace xpu_hmos7 {

inline std::atomic<uint64_t> &align32_alloc_counter() {
    static std::atomic<uint64_t> cnt{0};
    return cnt;
}

inline std::atomic<bool> &align32_invariant_ok() {
    static std::atomic<bool> ok{true};
    return ok;
}

// Mandatory 32-byte aligned buffer via posix_memalign(&ptr, 32, aligned_bytes),
// enforcing Huawei Da Vinci SMMU (`smmu_davinci`) 32B datablock alignment.
class AlignedBuffer32 {
public:
    AlignedBuffer32() = default;

    explicit AlignedBuffer32(size_t requested_bytes) {
        allocate(requested_bytes);
    }

    ~AlignedBuffer32() {
        reset();
    }

    AlignedBuffer32(const AlignedBuffer32 &) = delete;
    AlignedBuffer32 &operator=(const AlignedBuffer32 &) = delete;

    AlignedBuffer32(AlignedBuffer32 &&other) noexcept
        : ptr_(other.ptr_), req_bytes_(other.req_bytes_), aligned_bytes_(other.aligned_bytes_) {
        other.ptr_ = nullptr;
        other.req_bytes_ = 0;
        other.aligned_bytes_ = 0;
    }

    AlignedBuffer32 &operator=(AlignedBuffer32 &&other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            req_bytes_ = other.req_bytes_;
            aligned_bytes_ = other.aligned_bytes_;
            other.ptr_ = nullptr;
            other.req_bytes_ = 0;
            other.aligned_bytes_ = 0;
        }
        return *this;
    }

    void allocate(size_t requested_bytes) {
        reset();
        req_bytes_ = requested_bytes;
        const size_t min_bytes = (requested_bytes == 0u) ? 32u : requested_bytes;
        aligned_bytes_ = (min_bytes + 31u) & ~static_cast<size_t>(31u);
        void *raw = nullptr;
        const int rc = posix_memalign(&raw, 32u, aligned_bytes_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
        if (rc != 0 || raw == nullptr || (addr % 32u) != 0u) {
            align32_invariant_ok().store(false, std::memory_order_relaxed);
            assert(rc == 0 && raw != nullptr && (addr % 32u) == 0u);
            std::abort();
        }
        std::memset(raw, 0, aligned_bytes_);
        ptr_ = raw;
        align32_alloc_counter().fetch_add(1u, std::memory_order_relaxed);
    }

    void reset() {
        if (ptr_ != nullptr) {
            std::free(ptr_);
            ptr_ = nullptr;
        }
        req_bytes_ = 0;
        aligned_bytes_ = 0;
    }

    template <typename T = uint8_t>
    T *as() {
        return static_cast<T *>(ptr_);
    }

    template <typename T = uint8_t>
    const T *as() const {
        return static_cast<const T *>(ptr_);
    }

    void *raw() { return ptr_; }
    const void *raw() const { return ptr_; }
    size_t requested_bytes() const { return req_bytes_; }
    size_t aligned_bytes() const { return aligned_bytes_; }

private:
    void *ptr_ = nullptr;
    size_t req_bytes_ = 0;
    size_t aligned_bytes_ = 0;
};

// Reference 9-state C99 comment/string lexical masking DFA transition delta(st, b).
inline uint32_t step_dfa_scalar(uint32_t st, uint8_t b) {
    switch (st) {
        case 0u:
            return (b == 47u) ? 1u : ((b == 34u) ? 5u : ((b == 39u) ? 7u : 0u));
        case 1u:
            return (b == 47u) ? 2u : ((b == 42u) ? 3u : ((b == 34u) ? 5u : ((b == 39u) ? 7u : 0u)));
        case 2u:
            return (b == 10u) ? 0u : 2u;
        case 3u:
            return (b == 42u) ? 4u : 3u;
        case 4u:
            return (b == 47u) ? 0u : ((b == 42u) ? 4u : 3u);
        case 5u:
            return (b == 92u) ? 6u : ((b == 34u) ? 0u : 5u);
        case 6u:
            return 5u;
        case 7u:
            return (b == 92u) ? 8u : ((b == 39u) ? 0u : 7u);
        default:
            return 7u;
    }
}

// 64-bit nibble-packed Psi-monoid composition: out[s] = b[a[s]] for s in 0..8.
inline uint64_t compose_psi64_scalar(uint64_t a, uint64_t b) {
    uint64_t out = 0ULL;
    for (uint32_t s = 0; s < 9u; ++s) {
        const uint32_t mid = static_cast<uint32_t>((a >> (4u * s)) & 0xFULL);
        const uint64_t nxt = (b >> (4u * mid)) & 0xFULL;
        out |= (nxt << (4u * s));
    }
    return out;
}

#if defined(__aarch64__)
inline uint8x16_t compose_psi_vec16_neon(uint8x16_t a, uint8x16_t b) {
    return vqtbl1q_u8(b, a);
}
#endif

struct Stage0Luts {
    uint8_t nxt[256][9]{};
    int32_t bdelta[256]{};
    uint64_t psi64[256]{};
    alignas(32) uint8_t psi_vec16[256][16]{};
    AlignedBuffer32 lut16_f32;     // [256, 16, 16] float32 (262,144 B, 32B-aligned)
    AlignedBuffer32 brace_lut_f32; // [256] float32 (1,024 B, 32B-aligned)

    Stage0Luts() : lut16_f32(256u * 16u * 16u * sizeof(float)), brace_lut_f32(256u * sizeof(float)) {
        float *lut16 = lut16_f32.as<float>();
        float *blut = brace_lut_f32.as<float>();
        for (uint32_t b = 0; b < 256u; ++b) {
            uint64_t word = 0ULL;
            for (uint32_t s = 0; s < 9u; ++s) {
                const uint32_t ns = step_dfa_scalar(s, static_cast<uint8_t>(b));
                nxt[b][s] = static_cast<uint8_t>(ns);
                lut16[b * 256u + s * 16u + ns] = 1.0f;
                word |= (static_cast<uint64_t>(ns & 0xFu) << (4u * s));
                psi_vec16[b][s] = static_cast<uint8_t>(ns);
            }
            for (uint32_t pad = 9u; pad < 16u; ++pad) {
                lut16[b * 256u + pad * 16u + pad] = 1.0f;
                word |= (static_cast<uint64_t>(pad) << (4u * pad));
                psi_vec16[b][pad] = static_cast<uint8_t>(pad);
            }
            psi64[b] = word;
            bdelta[b] = 0;
            blut[b] = 0.0f;
        }
        bdelta[123] = 1;
        bdelta[125] = -1;
        blut[123] = 1.0f;
        blut[125] = -1.0f;
    }
};

struct VerifyCounts {
    size_t tiles_verified = 0;
    size_t state_errors = 0;
    size_t brace_errors = 0;
    size_t onehot_errors = 0;
    int32_t final_dfa_state = 0;
    int64_t total_raw_brace_delta = 0;
};

struct CorpusMetrics {
    bool executed = false;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double mib_s = 0.0;
    std::vector<double> runs_ms;
    VerifyCounts verify;
};

inline CorpusMetrics compute_latency_metrics(
    const std::vector<double> &runs_ms,
    size_t padded_bytes,
    const VerifyCounts &ver
) {
    CorpusMetrics m;
    m.executed = !runs_ms.empty();
    m.runs_ms = runs_ms;
    m.verify = ver;
    if (runs_ms.empty()) {
        return m;
    }
    std::vector<double> sorted = runs_ms;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    if ((n % 2u) == 1u) {
        m.median_ms = sorted[n / 2u];
    } else {
        m.median_ms = 0.5 * (sorted[n / 2u - 1u] + sorted[n / 2u]);
    }
    const double pos = 0.95 * static_cast<double>(n - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    m.p95_ms = sorted[lo] + frac * (sorted[hi] - sorted[lo]);

    const double mib = static_cast<double>(padded_bytes) / (1024.0 * 1024.0);
    const double sec = std::max(m.median_ms / 1000.0, 1e-9);
    m.mib_s = mib / sec;
    return m;
}

class CorpusOracle {
public:
    size_t raw_len = 0;
    size_t padded_len = 0;
    size_t num_tiles = 0;
    size_t line_count = 0;
    AlignedBuffer32 padded_buf;
    std::vector<uint8_t> ref_tile_fn; // [num_tiles * 9]
    std::vector<int32_t> ref_braces;  // [num_tiles]
    int32_t final_dfa_state = 0;
    int64_t total_raw_brace_delta = 0;

    void init(const uint8_t *raw_bytes, size_t len, const Stage0Luts &luts) {
        raw_len = len;
        const size_t pad = (16u - (len % 16u)) % 16u;
        padded_len = len + pad;
        num_tiles = padded_len / 16u;

        line_count = 0;
        for (size_t i = 0; i < len; ++i) {
            if (raw_bytes[i] == static_cast<uint8_t>('\n')) {
                ++line_count;
            }
        }
        if (len > 0 && raw_bytes[len - 1] != static_cast<uint8_t>('\n')) {
            ++line_count;
        }

        padded_buf.allocate(padded_len);
        uint8_t *dst = padded_buf.as<uint8_t>();
        if (len > 0) {
            std::memcpy(dst, raw_bytes, len);
        }
        for (size_t i = 0; i < pad; ++i) {
            dst[len + i] = static_cast<uint8_t>(' ');
        }

        ref_tile_fn.resize(num_tiles * 9u);
        ref_braces.resize(num_tiles);

        int32_t cur_state = 0;
        int64_t total_br = 0;
        for (size_t t = 0; t < num_tiles; ++t) {
            const uint8_t *tile = dst + t * 16u;
            int32_t br = 0;
            for (uint32_t col = 0; col < 16u; ++col) {
                br += luts.bdelta[tile[col]];
            }
            ref_braces[t] = br;
            total_br += br;

            for (uint32_t s0 = 0; s0 < 9u; ++s0) {
                uint32_t st = s0;
                for (uint32_t col = 0; col < 16u; ++col) {
                    st = luts.nxt[tile[col]][st];
                }
                ref_tile_fn[t * 9u + s0] = static_cast<uint8_t>(st);
            }
            cur_state = static_cast<int32_t>(ref_tile_fn[t * 9u + static_cast<uint32_t>(cur_state)]);
        }
        final_dfa_state = cur_state;
        total_raw_brace_delta = total_br;
    }

    VerifyCounts verify_mats_and_braces(
        const float *mats,
        size_t mat_dim,
        const int64_t *braces_i64,
        const float *braces_f32
    ) const {
        VerifyCounts vc;
        vc.tiles_verified = num_tiles;
        int32_t pred_seq_state = 0;
        int32_t ref_seq_state = 0;
        int64_t br_sum = 0;

        for (size_t t = 0; t < num_tiles; ++t) {
            const float *m = mats + t * mat_dim * mat_dim;
            uint8_t pred_row[9]{};
            for (uint32_t r = 0; r < 9u; ++r) {
                int row_sum = 0;
                int best_c = 0;
                float best_v = m[r * mat_dim];
                for (uint32_t c = 0; c < 9u; ++c) {
                    const float v = m[r * mat_dim + c];
                    const int iv = static_cast<int>(std::lrint(v));
                    if (iv != 0 && iv != 1) {
                        ++vc.onehot_errors;
                    }
                    row_sum += iv;
                    if (v > best_v) {
                        best_v = v;
                        best_c = static_cast<int>(c);
                    }
                }
                if (row_sum != 1) {
                    ++vc.onehot_errors;
                }
                pred_row[r] = static_cast<uint8_t>(best_c);
                if (pred_row[r] != ref_tile_fn[t * 9u + r]) {
                    ++vc.state_errors;
                }
            }
            pred_seq_state = static_cast<int32_t>(pred_row[pred_seq_state]);
            ref_seq_state = static_cast<int32_t>(ref_tile_fn[t * 9u + static_cast<uint32_t>(ref_seq_state)]);
            if (pred_seq_state != ref_seq_state) {
                ++vc.state_errors;
            }

            const int64_t p_br = (braces_i64 != nullptr)
                ? braces_i64[t]
                : static_cast<int64_t>(std::llround(braces_f32[t]));
            br_sum += p_br;
            if (p_br != static_cast<int64_t>(ref_braces[t])) {
                ++vc.brace_errors;
            }
        }
        vc.state_errors += vc.onehot_errors;
        vc.final_dfa_state = pred_seq_state;
        vc.total_raw_brace_delta = br_sum;
        return vc;
    }

    VerifyCounts verify_psi64_and_braces(const uint64_t *words, const int32_t *braces) const {
        VerifyCounts vc;
        vc.tiles_verified = num_tiles;
        int32_t pred_seq_state = 0;
        int32_t ref_seq_state = 0;
        int64_t br_sum = 0;

        for (size_t t = 0; t < num_tiles; ++t) {
            const uint64_t w = words[t];
            uint8_t pred_row[9]{};
            for (uint32_t s = 0; s < 9u; ++s) {
                pred_row[s] = static_cast<uint8_t>((w >> (4u * s)) & 0xFULL);
                if (pred_row[s] != ref_tile_fn[t * 9u + s]) {
                    ++vc.state_errors;
                }
            }
            pred_seq_state = static_cast<int32_t>(pred_row[pred_seq_state]);
            ref_seq_state = static_cast<int32_t>(ref_tile_fn[t * 9u + static_cast<uint32_t>(ref_seq_state)]);
            if (pred_seq_state != ref_seq_state) {
                ++vc.state_errors;
            }
            br_sum += braces[t];
            if (braces[t] != ref_braces[t]) {
                ++vc.brace_errors;
            }
        }
        vc.final_dfa_state = pred_seq_state;
        vc.total_raw_brace_delta = br_sum;
        return vc;
    }
};

// Build deterministic 16 MiB (16,777,216 B = 1,048,576 tiles) stress corpus matching portable_xpu_probe.py.
inline AlignedBuffer32 build_stress_16mib_corpus(const uint8_t *real_raw, size_t real_len) {
    static constexpr size_t kStressBytes = 16u * 1024u * 1024u;
    static const char kTortureSeed[] =
        "/* { nested /* comment */ ** / } */\n"
        "// single-line comment with { unbalanced brace & trailing /*\n"
        "const char *s = \"escaped \\\" { brace } \\\\\";\n"
        "char c1 = '{', c2 = '\\'', c3 = '\\\\'; int f(int x) { return (x + 1); }\n";
    const size_t seed_len = sizeof(kTortureSeed) - 1u;

    std::vector<uint8_t> unit;
    unit.reserve(real_len + 1u + seed_len);
    unit.insert(unit.end(), real_raw, real_raw + real_len);
    unit.push_back(static_cast<uint8_t>('\n'));
    unit.insert(
        unit.end(),
        reinterpret_cast<const uint8_t *>(kTortureSeed),
        reinterpret_cast<const uint8_t *>(kTortureSeed) + seed_len
    );

    AlignedBuffer32 out(kStressBytes);
    uint8_t *dst = out.as<uint8_t>();
    size_t written = 0;
    while (written < kStressBytes) {
        const size_t chunk = std::min(unit.size(), kStressBytes - written);
        std::memcpy(dst + written, unit.data(), chunk);
        written += chunk;
    }
    return out;
}

inline CorpusMetrics run_arm64_psi64_corpus(
    const CorpusOracle &oracle,
    const Stage0Luts &luts,
    int warmup,
    int formal_runs
) {
    const size_t n_tiles = oracle.num_tiles;
    AlignedBuffer32 words_buf(n_tiles * sizeof(uint64_t));
    AlignedBuffer32 braces_buf(n_tiles * sizeof(int32_t));
    uint64_t *words_out = words_buf.as<uint64_t>();
    int32_t *braces_out = braces_buf.as<int32_t>();
    const uint8_t *src = oracle.padded_buf.as<uint8_t>();

    auto run_once = [&]() {
#if defined(__aarch64__)
        const uint8x16_t v_lbrace = vdupq_n_u8(static_cast<uint8_t>('{'));
        const uint8x16_t v_rbrace = vdupq_n_u8(static_cast<uint8_t>('}'));
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint8_t *tile = src + t * 16u;
            const uint8x16_t raw_v = vld1q_u8(tile);
            const uint8x16_t open_m = vceqq_u8(raw_v, v_lbrace);
            const uint8x16_t close_m = vceqq_u8(raw_v, v_rbrace);
            const int32_t open_cnt = static_cast<int32_t>(vaddvq_u8(vshrq_n_u8(open_m, 7)));
            const int32_t close_cnt = static_cast<int32_t>(vaddvq_u8(vshrq_n_u8(close_m, 7)));
            braces_out[t] = open_cnt - close_cnt;

            uint8x16_t m0 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[0]]), vld1q_u8(luts.psi_vec16[tile[1]]));
            uint8x16_t m1 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[2]]), vld1q_u8(luts.psi_vec16[tile[3]]));
            uint8x16_t m2 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[4]]), vld1q_u8(luts.psi_vec16[tile[5]]));
            uint8x16_t m3 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[6]]), vld1q_u8(luts.psi_vec16[tile[7]]));
            uint8x16_t m4 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[8]]), vld1q_u8(luts.psi_vec16[tile[9]]));
            uint8x16_t m5 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[10]]), vld1q_u8(luts.psi_vec16[tile[11]]));
            uint8x16_t m6 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[12]]), vld1q_u8(luts.psi_vec16[tile[13]]));
            uint8x16_t m7 = compose_psi_vec16_neon(vld1q_u8(luts.psi_vec16[tile[14]]), vld1q_u8(luts.psi_vec16[tile[15]]));

            uint8x16_t q0 = compose_psi_vec16_neon(m0, m1);
            uint8x16_t q1 = compose_psi_vec16_neon(m2, m3);
            uint8x16_t q2 = compose_psi_vec16_neon(m4, m5);
            uint8x16_t q3 = compose_psi_vec16_neon(m6, m7);

            uint8x16_t h0 = compose_psi_vec16_neon(q0, q1);
            uint8x16_t h1 = compose_psi_vec16_neon(q2, q3);
            uint8x16_t res = compose_psi_vec16_neon(h0, h1);

            alignas(16) uint8_t lanes[16];
            vst1q_u8(lanes, res);
            uint64_t packed = 0ULL;
            for (uint32_t s = 0; s < 9u; ++s) {
                packed |= (static_cast<uint64_t>(lanes[s] & 0xFu) << (4u * s));
            }
            words_out[t] = packed;
        }
#else
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint8_t *tile = src + t * 16u;
            int32_t br = 0;
            uint64_t acc = luts.psi64[tile[0]];
            br += luts.bdelta[tile[0]];
            for (uint32_t col = 1u; col < 16u; ++col) {
                acc = compose_psi64_scalar(acc, luts.psi64[tile[col]]);
                br += luts.bdelta[tile[col]];
            }
            words_out[t] = acc;
            braces_out[t] = br;
        }
#endif
    };

    for (int w = 0; w < std::max(1, warmup); ++w) {
        run_once();
    }
    const VerifyCounts ver = oracle.verify_psi64_and_braces(words_out, braces_out);

    std::vector<double> timings;
    timings.reserve(static_cast<size_t>(formal_runs));
    for (int r = 0; r < formal_runs; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        run_once();
        const auto t1 = std::chrono::steady_clock::now();
        timings.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return compute_latency_metrics(timings, oracle.padded_len, ver);
}

} // namespace xpu_hmos7
