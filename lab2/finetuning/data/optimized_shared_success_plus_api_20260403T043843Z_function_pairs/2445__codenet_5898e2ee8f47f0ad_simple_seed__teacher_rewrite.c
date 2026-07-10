/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2445
 * Dataset record id: teacher::codenet_5898e2ee8f47f0ad_simple_seed::grounded_direct_v1
 * sample_id: codenet_5898e2ee8f47f0ad_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int bfs_neighbor_relax(const char *hw, int *d, int H, int W, int pH, int pW) {
    int base = d[pH * W + pW];
    int pushed = 0;
    for (int i = 0; i < 4; ++i) {
        int nH = pH + (i == 0) - (i == 1);
        int nW = pW + (i == 2) - (i == 3);
        int in = (unsigned)nH < (unsigned)H && (unsigned)nW < (unsigned)W;
        int idx = in ? (nH * W + nW) : (pH * W + pW);
        int can = in && hw[idx] != 'X' && d[idx] < 0;
        d[idx] = can ? (base + 1) : d[idx];
        pushed += can;
    }
    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_neighbor_relax(const char *hw, int *d, int H, int W, int pH, int pW)
{
    const int base_idx = pH * W + pW;
    const int base = d[base_idx];

    const int32_t dH[4] = {1, -1, 0, 0};
    const int32_t dW[4] = {0, 0, 1, -1};

    size_t vl = __riscv_vsetvl_e32m4(4);
    const vint32m4_t vdH = __riscv_vle32_v_i32m4(dH, vl);
    const vint32m4_t vdW = __riscv_vle32_v_i32m4(dW, vl);

    const vint32m4_t vpH = __riscv_vmv_v_x_i32m4(pH, vl);
    const vint32m4_t vpW = __riscv_vmv_v_x_i32m4(pW, vl);

    const vint32m4_t vnh = __riscv_vadd_vv_i32m4(vpH, vdH, vl);
    const vint32m4_t vnw = __riscv_vadd_vv_i32m4(vpW, vdW, vl);

    const vuint32m4_t vnh_u = __riscv_vreinterpret_v_i32m4_u32m4(vnh);
    const vuint32m4_t vnw_u = __riscv_vreinterpret_v_i32m4_u32m4(vnw);

    const vbool8_t in_h = __riscv_vmsltu_vx_u32m4_b8(vnh_u, (uint32_t)H, vl);
    const vbool8_t in_w = __riscv_vmsltu_vx_u32m4_b8(vnw_u, (uint32_t)W, vl);
    const vbool8_t in = __riscv_vmand_mm_b8(in_h, in_w, vl);

    const vint32m4_t vidx_in =
        __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vnh, (int32_t)W, vl), vnw, vl);
    const vint32m4_t vbase_idx = __riscv_vmv_v_x_i32m4(base_idx, vl);
    const vint32m4_t vidx = __riscv_vmerge_vvm_i32m4(vbase_idx, vidx_in, in, vl);
    const vuint32m4_t idx_u = __riscv_vreinterpret_v_i32m4_u32m4(vidx);

    size_t vl8 = __riscv_vsetvl_e8m1(vl);
    const vuint8m1_t hwv = __riscv_vluxei32_v_u8m1_m(in, (const uint8_t *)hw, idx_u, vl8);
    const vbool8_t not_x = __riscv_vmsne_vx_u8m1_b8(hwv, (uint8_t)'X', vl8);

    vl = __riscv_vsetvl_e32m4(vl);
    const vbool8_t ok = __riscv_vmand_mm_b8(in, not_x, vl);

    const vuint32m4_t didx = __riscv_vsll_vx_u32m4(idx_u, 2, vl);
    const vint32m4_t dv = __riscv_vluxei32_v_i32m4((const int *)d, didx, vl);
    const vbool8_t neg = __riscv_vmslt_vx_i32m4_b8(dv, 0, vl);

    const vbool8_t can = __riscv_vmand_mm_b8(ok, neg, vl);
    __riscv_vsuxei32_v_i32m4_m(
        can, (int *)d, didx, __riscv_vmv_v_x_i32m4((int32_t)(base + 1), vl), vl);

    return (int)__riscv_vcpop_m_b8(can, vl);
}
