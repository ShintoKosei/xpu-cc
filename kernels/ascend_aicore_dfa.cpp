// SPDX-License-Identifier: Apache-2.0
// Huawei Ascend Da Vinci AI Core (`Ascend 910B` / `310P` / `310B`) `AscendC` Tensorized Lexer Kernel
// Build with Huawei CANN BiSheng Compiler:
//   bisheng -x asc --cce-aicore-arch=dav-c220 -O3 -c ascend_aicore_dfa.cpp -o ascend_aicore_dfa.o
// Verification Tier C: Host C++17 functional twin (`#else` branch) compiled & executed via `g++ -O3 -Werror` in CI;
// physical Ascend 910B/310P NPU card execution requires Huawei CANN `bisheng` + `kernel_operator.h`.
// Offline ONNX -> Da Vinci OM compilation via CANN ATC:
//   atc --framework=5 --model=npu_dfa_16.onnx --output=npu_dfa_16 --soc_version=Ascend910B2

#include <stdint.h>
#include <stddef.h>

#if __has_include("kernel_operator.h")
#include "kernel_operator.h"
#else
// Clean-room CANN 8.0 / 9.1 `AscendC` executable host twin for standalone CI compilation & functional verification
#include <stdlib.h>
#include <string.h>
#define __aicore__
#define __global__
#define __gm__
typedef uint8_t *GM_ADDR;
namespace AscendC {
enum class QuePosition : int { VECIN = 0, VECOUT = 1, VECCALC = 2, A1 = 3, B1 = 4, CO1 = 5 };
using TPosition = QuePosition;
template <typename T> struct LocalTensor {
    T *ptr;
    T GetValue(uint32_t idx) const { return ptr[idx]; }
    void SetValue(uint32_t idx, T v) const { ptr[idx] = v; }
    LocalTensor operator[](uint32_t offset) const { return LocalTensor{ptr + offset}; }
};
template <typename T> struct GlobalTensor {
    T *ptr;
    void SetGlobalBuffer(T *buf, uint32_t /*len*/ = 0) { ptr = buf; }
    GlobalTensor operator[](uint32_t offset) const { return GlobalTensor{ptr + offset}; }
};
template <QuePosition Pos, int32_t Depth> struct TQue {
    uint8_t *backing = nullptr;
    uint32_t slot_bytes = 0;
    ~TQue() { free(backing); }
    void init_bytes(uint32_t bytes) { slot_bytes = bytes; backing = static_cast<uint8_t *>(calloc(1, bytes ? bytes : 64)); }
    template <typename T> LocalTensor<T> AllocTensor() { return LocalTensor<T>{reinterpret_cast<T *>(backing)}; }
    template <typename T> LocalTensor<T> DeQue() { return LocalTensor<T>{reinterpret_cast<T *>(backing)}; }
    template <typename T> void EnQue(const LocalTensor<T> &) {}
    template <typename T> void FreeTensor(const LocalTensor<T> &) {}
};
template <TPosition Pos> struct TBuf {
    uint8_t *backing = nullptr;
    ~TBuf() { free(backing); }
    void init_bytes(uint32_t bytes) { backing = static_cast<uint8_t *>(calloc(1, bytes ? bytes : 64)); }
    template <typename T> LocalTensor<T> Get() { return LocalTensor<T>{reinterpret_cast<T *>(backing)}; }
};
struct TPipe {
    template <typename Q> void InitBuffer(Q &q, int32_t /*num*/, uint32_t bytes) { q.init_bytes(bytes); }
    template <typename B> void InitBuffer(B &b, uint32_t bytes) { b.init_bytes(bytes); }
};
struct MmadParams { uint16_t m = 16; uint16_t n = 16; uint16_t k = 16; bool cmatrixInitVal = true; };
template <typename T> inline void DataCopy(const LocalTensor<T> &dst, const GlobalTensor<T> &src, uint32_t count) {
    memcpy(dst.ptr, src.ptr, static_cast<size_t>(count) * sizeof(T));
}
template <typename T> inline void DataCopy(const GlobalTensor<T> &dst, const LocalTensor<T> &src, uint32_t count) {
    memcpy(dst.ptr, src.ptr, static_cast<size_t>(count) * sizeof(T));
}
template <typename DstT, typename SrcT>
inline void Mmad(const LocalTensor<DstT> &c, const LocalTensor<SrcT> &a, const LocalTensor<SrcT> &b, const MmadParams &p) {
    for (uint16_t i = 0; i < p.m; ++i) {
        for (uint16_t j = 0; j < p.n; ++j) {
            DstT acc = 0;
            for (uint16_t k = 0; k < p.k; ++k) {
                acc += static_cast<DstT>(a.GetValue(i * p.k + k)) * static_cast<DstT>(b.GetValue(k * p.n + j));
            }
            c.SetValue(i * p.n + j, acc);
        }
    }
}
inline uint32_t GetBlockIdx() { return 0; }
inline uint32_t GetBlockNum() { return 1; }
} // namespace AscendC
#endif

namespace xpu_cc_ascend {

constexpr int32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t TILE_BYTES = 16;            // 16 source bytes per Cube reduction group
constexpr uint32_t CUBE_FRACTAL_DIM = 16;      // Da Vinci Cube native 16x16x16 Fractal shape (`C0 = 16`)
constexpr uint32_t FRACTAL_ELEMS = 16 * 16;    // 256 B per padded 16x16 INT8 transition matrix (8x 32B datablocks)
constexpr uint32_t LUT_TOTAL_BYTES = 256 * FRACTAL_ELEMS; // 65,536 B (fits inside 192 KiB Unified Buffer `UB`!)

class KernelDfaCubeMonoid {
public:
    __aicore__ inline KernelDfaCubeMonoid() = default;

    __aicore__ inline void Init(
        GM_ADDR src_gm,
        GM_ADDR lut_256x16x16_gm,
        GM_ADDR out_tile_mats_gm,
        GM_ADDR out_brace_deltas_gm,
        uint32_t total_tiles
    ) {
        uint32_t core_id = AscendC::GetBlockIdx();
        uint32_t num_cores = AscendC::GetBlockNum();
        uint32_t tiles_per_core = (total_tiles + num_cores - 1) / num_cores;
        this->start_tile_ = core_id * tiles_per_core;
        uint32_t end_tile = this->start_tile_ + tiles_per_core;
        if (end_tile > total_tiles) {
            end_tile = total_tiles;
        }
        this->core_tiles_ = (end_tile > this->start_tile_) ? (end_tile - this->start_tile_) : 0;

        this->srcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(src_gm), total_tiles * TILE_BYTES);
        this->lutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(lut_256x16x16_gm), LUT_TOTAL_BYTES);
        this->outMatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out_tile_mats_gm), total_tiles * FRACTAL_ELEMS);
        this->outDeltaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out_brace_deltas_gm), total_tiles * 16);

        // Allocate 32-byte-aligned ping-pong queues and Unified Buffer (`UB`) scratchpads
        this->pipe_.InitBuffer(this->inQueueSrc_, DOUBLE_BUFFER_NUM, 32);
        this->pipe_.InitBuffer(this->outQueueMat_, DOUBLE_BUFFER_NUM, FRACTAL_ELEMS);
        this->pipe_.InitBuffer(this->lutUbBuf_, LUT_TOTAL_BYTES);
        this->pipe_.InitBuffer(this->pingMatBuf_, TILE_BYTES * FRACTAL_ELEMS);
        this->pipe_.InitBuffer(this->pongMatBuf_, (TILE_BYTES / 2) * FRACTAL_ELEMS);
        this->pipe_.InitBuffer(this->l0cAccBuf_, FRACTAL_ELEMS * sizeof(int32_t));

        // Pin the entire 64 KiB `256 x 16 x 16` DFA transition LUT into AI Core Unified Buffer once!
        AscendC::LocalTensor<int8_t> lutLocal = this->lutUbBuf_.Get<int8_t>();
        AscendC::DataCopy(lutLocal, this->lutGm_, LUT_TOTAL_BYTES);
    }

    __aicore__ inline void Process() {
        for (uint32_t t = 0; t < this->core_tiles_; ++t) {
            CopyIn(t);
            ComputeCubeTree(t);
            CopyOut(t);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t local_t) {
        AscendC::LocalTensor<uint8_t> srcLocal = this->inQueueSrc_.AllocTensor<uint8_t>();
        uint32_t gm_byte_off = (this->start_tile_ + local_t) * TILE_BYTES;
        // 32B-aligned MTE2 async DMA load from HBM Global Memory -> Unified Buffer
        AscendC::DataCopy(srcLocal, this->srcGm_[gm_byte_off], 32);
        this->inQueueSrc_.EnQue(srcLocal);
    }

    __aicore__ inline void ComputeCubeTree(uint32_t /*local_t*/) {
        AscendC::LocalTensor<uint8_t> srcLocal = this->inQueueSrc_.DeQue<uint8_t>();
        AscendC::LocalTensor<int8_t> outLocal = this->outQueueMat_.AllocTensor<int8_t>();
        AscendC::LocalTensor<int8_t> lutLocal = this->lutUbBuf_.Get<int8_t>();
        AscendC::LocalTensor<int8_t> stageA = this->pingMatBuf_.Get<int8_t>();
        AscendC::LocalTensor<int8_t> stageB = this->pongMatBuf_.Get<int8_t>();
        AscendC::LocalTensor<int32_t> l0cAcc = this->l0cAccBuf_.Get<int32_t>();

        // Step 1: Parallel UB Gather — map 16 source bytes -> 16 x (16x16 INT8 Fractal transition matrices)
        for (uint32_t lane = 0; lane < TILE_BYTES; ++lane) {
            uint32_t byte_val = static_cast<uint32_t>(srcLocal.GetValue(lane));
            uint32_t lut_off = byte_val * FRACTAL_ELEMS;
            uint32_t dst_off = lane * FRACTAL_ELEMS;
            for (uint32_t k = 0; k < FRACTAL_ELEMS; ++k) {
                stageA.SetValue(dst_off + k, lutLocal.GetValue(lut_off + k));
            }
        }

        // Step 2: 4-Stage `log2(16)` Da Vinci Cube `16x16x16` `Mmad` Associative Tree Reduction
        //         16 -> 8 -> 4 -> 2 -> 1 (`Phi(g o f) = Phi(f) * Phi(g)`)
        AscendC::MmadParams mmad_cfg;
        mmad_cfg.m = CUBE_FRACTAL_DIM;
        mmad_cfg.n = CUBE_FRACTAL_DIM;
        mmad_cfg.k = CUBE_FRACTAL_DIM;
        mmad_cfg.cmatrixInitVal = true;

        for (uint32_t width = 8; width >= 1; width >>= 1) {
            for (uint32_t i = 0; i < width; ++i) {
                AscendC::Mmad(
                    l0cAcc,
                    stageA[(2 * i) * FRACTAL_ELEMS],
                    stageA[(2 * i + 1) * FRACTAL_ELEMS],
                    mmad_cfg
                );
                AscendC::LocalTensor<int8_t> dst = (width == 1) ? outLocal : stageB[i * FRACTAL_ELEMS];
                for (uint32_t e = 0; e < FRACTAL_ELEMS; ++e) {
                    dst.SetValue(e, static_cast<int8_t>(l0cAcc.GetValue(e)));
                }
            }
            if (width > 1) {
                for (uint32_t c = 0; c < width * FRACTAL_ELEMS; ++c) {
                    stageA.SetValue(c, stageB.GetValue(c));
                }
            }
        }

        this->outQueueMat_.EnQue(outLocal);
        this->inQueueSrc_.FreeTensor(srcLocal);
    }

    __aicore__ inline void CopyOut(uint32_t local_t) {
        AscendC::LocalTensor<int8_t> outLocal = this->outQueueMat_.DeQue<int8_t>();
        uint32_t gm_mat_off = (this->start_tile_ + local_t) * FRACTAL_ELEMS;
        // 32B-aligned MTE3 async DMA store (`256 B` = 8 datablocks) from UB -> HBM Global Memory
        AscendC::DataCopy(this->outMatGm_[gm_mat_off], outLocal, FRACTAL_ELEMS);
        this->outQueueMat_.FreeTensor(outLocal);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueSrc_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueMat_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lutUbBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pingMatBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pongMatBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> l0cAccBuf_;

    AscendC::GlobalTensor<uint8_t> srcGm_;
    AscendC::GlobalTensor<int8_t> lutGm_;
    AscendC::GlobalTensor<int8_t> outMatGm_;
    AscendC::GlobalTensor<int32_t> outDeltaGm_;

    uint32_t start_tile_ = 0;
    uint32_t core_tiles_ = 0;
};

} // namespace xpu_cc_ascend

extern "C" __global__ __aicore__ void ascend_dfa_monoid_kernel(
    GM_ADDR src_gm,
    GM_ADDR lut_256x16x16_gm,
    GM_ADDR out_tile_mats_gm,
    GM_ADDR out_brace_deltas_gm,
    uint32_t total_tiles
) {
    xpu_cc_ascend::KernelDfaCubeMonoid op;
    op.Init(src_gm, lut_256x16x16_gm, out_tile_mats_gm, out_brace_deltas_gm, total_tiles);
    op.Process();
}
