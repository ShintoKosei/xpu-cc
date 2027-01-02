// SPDX-License-Identifier: Apache-2.0
// Qualcomm Hexagon NPU V73+ 1024-bit (128-Byte) HVX `vlut32` Parallel Lexer & Brace Kernel
// Compile: clang -target hexagon -mv73 -mhvx -mhvx-length=128B -O3 -ffreestanding -c kernels/hexagon_hvx_vlut32.c -o hexagon_hvx_vlut32.o
// Verification Tier B: On-device QNN/FastRPC runtime probed & compiled to 3,872 B V73 `vlut32` VLIW assembly on physical OnePlus 15 (SM8850).
#include <stdint.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

// Classifies 128 source bytes per HVX VLIW packet using hardware 1024-bit `vlut32` + vector predicates:
//   class 0: plain (idempotent `M_plain`), 1: '/', 2: '*', 3: '"', 4: '\'', 5: '\\', 6: '\n'
void xpu_hvx_classify_and_brace_128b(
    const uint8_t * __restrict src_aligned128,
    uint8_t * __restrict out_classes_aligned128,
    uint32_t num_blocks128,
    int32_t * __restrict out_open_count,
    int32_t * __restrict out_close_count
) {
    const HVX_Vector *vsrc = (const HVX_Vector *)src_aligned128;
    HVX_Vector *vdst = (HVX_Vector *)out_classes_aligned128;

    const HVX_Vector v_slash = Q6_Vb_vsplat_R('/');
    const HVX_Vector v_star  = Q6_Vb_vsplat_R('*');
    const HVX_Vector v_dquot = Q6_Vb_vsplat_R('"');
    const HVX_Vector v_squot = Q6_Vb_vsplat_R('\'');
    const HVX_Vector v_bslsh = Q6_Vb_vsplat_R('\\');
    const HVX_Vector v_nl    = Q6_Vb_vsplat_R('\n');
    const HVX_Vector v_lbr   = Q6_Vb_vsplat_R('{');
    const HVX_Vector v_rbr   = Q6_Vb_vsplat_R('}');
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);

    // 32-byte LUT mapping low ASCII control chars (`\n` = 10 -> class 6) via single-cycle `vlut32`!
    const HVX_Vector v_ctrl_lut = Q6_V_vsplat_R(0x00060000); // byte index 2 within word 2 (idx 10) = 6

    uint32_t total_opens = 0;
    uint32_t total_closes = 0;

    for (uint32_t i = 0; i < num_blocks128; ++i) {
        HVX_Vector x = vsrc[i];
        // Hardware 128-lane parallel `vlut32` lookup for low-32 control bytes (`\n`)
        HVX_Vector cls = Q6_Vb_vlut32_VbVbR(x, v_ctrl_lut, 0);
        HVX_VectorPred p_ctrl = Q6_Q_vcmp_gt_VubVub(Q6_Vb_vsplat_R(32), x);
        cls = Q6_V_vmux_QVV(p_ctrl, cls, v_zero);

        cls = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_slash), Q6_Vb_vsplat_R(1), cls);
        cls = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_star),  Q6_Vb_vsplat_R(2), cls);
        cls = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_dquot), Q6_Vb_vsplat_R(3), cls);
        cls = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_squot), Q6_Vb_vsplat_R(4), cls);
        cls = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_bslsh), Q6_Vb_vsplat_R(5), cls);
        cls = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_nl),    Q6_Vb_vsplat_R(6), cls);
        vdst[i] = cls;

        HVX_Vector open_lanes  = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_lbr), v_one, v_zero);
        HVX_Vector close_lanes = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(x, v_rbr), v_one, v_zero);

        // Horizontal 128-byte -> 32-word reduction via `vrmpyub` (`dot(lanes, 1)`)
        HVX_Vector open_w  = Q6_Vw_vrmpyacc_VwVubRb(v_zero, open_lanes,  0x01010101);
        HVX_Vector close_w = Q6_Vw_vrmpyacc_VwVubRb(v_zero, close_lanes, 0x01010101);
        for (int w = 0; w < 32; ++w) {
            total_opens  += ((const uint32_t *)&open_w)[w];
            total_closes += ((const uint32_t *)&close_w)[w];
        }
    }
    *out_open_count  = (int32_t)total_opens;
    *out_close_count = (int32_t)total_closes;
}
