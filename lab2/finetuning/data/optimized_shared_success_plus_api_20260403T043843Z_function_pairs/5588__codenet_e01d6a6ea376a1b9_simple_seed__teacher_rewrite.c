/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5588
 * Dataset record id: teacher::codenet_e01d6a6ea376a1b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_e01d6a6ea376a1b9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void make_next_stone_row(int H, int W, int *restrict next_stone_row, const unsigned char *restrict to_disappear) {
    for (int i = H - 1; i >= 0; --i) {
        for (int j = 0; j < W; ++j) {
            int v = (i == H - 1) ? (H - 1) : (next_stone_row[(i + 1) * W + j] - 1);
            v = (v < -1) ? -1 : v;
            for (; v >= 0 && to_disappear[v * W + j]; --v) {
            }
            next_stone_row[i * W + j] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void make_next_stone_row(int H, int W, int *restrict next_stone_row, const unsigned char *restrict to_disappear)
{
    for (int i = H - 1; i >= 0; --i) {
        int row_off = i * W;
        int j = 0;

        if (i == H - 1) {
            while (j < W) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(W - j));

                vint32m4_t v = __riscv_vmv_v_x_i32m4((int32_t)(H - 1), vl);
                vuint32m4_t vcol = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), (uint32_t)j, vl);
                size_t vl8 = __riscv_vsetvl_e8m1(vl);

                while (1) {
                    vbool8_t m_ge0 = __riscv_vmsge_vx_i32m4_b8(v, 0, vl);
                    vbool8_t m_neg = __riscv_vmnot_m_b8(m_ge0, vl);

                    vint32m4_t vpos = __riscv_vmerge_vxm_i32m4(v, 0, m_neg, vl);
                    vuint32m4_t vpos_u = __riscv_vreinterpret_v_i32m4_u32m4(vpos);
                    vuint32m4_t vidx = __riscv_vmul_vx_u32m4(vpos_u, (uint32_t)W, vl);
                    vidx = __riscv_vadd_vv_u32m4(vidx, vcol, vl);

                    vuint8m1_t vdisp = __riscv_vluxei32_v_u8m1((const uint8_t *)to_disappear, vidx, vl8);
                    vbool8_t m_disp = __riscv_vmsne_vx_u8m1_b8(vdisp, (uint8_t)0, vl8);
                    vbool8_t m_dec = __riscv_vmand_mm_b8(m_ge0, m_disp, vl);

                    if (__riscv_vcpop_m_b8(m_dec, vl) == 0) break;

                    vint32m4_t vdec = __riscv_vadd_vx_i32m4(v, -1, vl);
                    v = __riscv_vmerge_vvm_i32m4(v, vdec, m_dec, vl);
                }

                __riscv_vse32_v_i32m4((int32_t *)(next_stone_row + row_off + j), v, vl);
                j += (int)vl;
            }
        } else {
            int below_off = (i + 1) * W;

            while (j < W) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(W - j));

                vint32m4_t below = __riscv_vle32_v_i32m4((const int32_t *)(next_stone_row + below_off + j), vl);
                vint32m4_t v = __riscv_vadd_vx_i32m4(below, -1, vl);
                vbool8_t m_lt = __riscv_vmslt_vx_i32m4_b8(v, -1, vl);
                v = __riscv_vmerge_vxm_i32m4(v, -1, m_lt, vl);

                vuint32m4_t vcol = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), (uint32_t)j, vl);
                size_t vl8 = __riscv_vsetvl_e8m1(vl);

                while (1) {
                    vbool8_t m_ge0 = __riscv_vmsge_vx_i32m4_b8(v, 0, vl);
                    vbool8_t m_neg = __riscv_vmnot_m_b8(m_ge0, vl);

                    vint32m4_t vpos = __riscv_vmerge_vxm_i32m4(v, 0, m_neg, vl);
                    vuint32m4_t vpos_u = __riscv_vreinterpret_v_i32m4_u32m4(vpos);
                    vuint32m4_t vidx = __riscv_vmul_vx_u32m4(vpos_u, (uint32_t)W, vl);
                    vidx = __riscv_vadd_vv_u32m4(vidx, vcol, vl);

                    vuint8m1_t vdisp = __riscv_vluxei32_v_u8m1((const uint8_t *)to_disappear, vidx, vl8);
                    vbool8_t m_disp = __riscv_vmsne_vx_u8m1_b8(vdisp, (uint8_t)0, vl8);
                    vbool8_t m_dec = __riscv_vmand_mm_b8(m_ge0, m_disp, vl);

                    if (__riscv_vcpop_m_b8(m_dec, vl) == 0) break;

                    vint32m4_t vdec = __riscv_vadd_vx_i32m4(v, -1, vl);
                    v = __riscv_vmerge_vvm_i32m4(v, vdec, m_dec, vl);
                }

                __riscv_vse32_v_i32m4((int32_t *)(next_stone_row + row_off + j), v, vl);
                j += (int)vl;
            }
        }
    }
}
