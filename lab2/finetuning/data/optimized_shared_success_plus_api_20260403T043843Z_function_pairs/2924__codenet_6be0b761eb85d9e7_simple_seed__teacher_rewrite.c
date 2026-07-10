/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2924
 * Dataset record id: teacher::codenet_6be0b761eb85d9e7_simple_seed::grounded_direct_v1
 * sample_id: codenet_6be0b761eb85d9e7_simple_seed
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
void compact_down_nonzero_5cols(int h, int m[restrict static 1][5]) {
    for (int x = 0; x < 5; ++x) {
        int fa = 0;
        for (int y = h - 1; y >= 0; --y) {
            int v = m[y][x];
            int is_zero = (v == 0);
            fa += is_zero;
            if (!is_zero && fa > 0) {
                m[y][x] = m[y + fa][x];
                m[y + fa][x] = v;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_down_nonzero_5cols(int h, int m[restrict static 1][5])
{
    if (h <= 0) {
        return;
    }

    const size_t vl = __riscv_vsetvl_e32m2(5);
    vint32m2_t vfa = __riscv_vmv_v_x_i32m2(0, vl);
    const vuint32m2_t vcol = __riscv_vid_v_u32m2(vl);
    const vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);

    for (int y = h - 1; y >= 0; --y) {
        vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)&m[y][0], vl);

        vbool16_t m_zero = __riscv_vmseq_vx_i32m2_b16(vrow, 0, vl);
        vfa = __riscv_vadd_vx_i32m2_m(m_zero, vfa, 1, vl);

        vbool16_t m_nonzero = __riscv_vmsne_vx_i32m2_b16(vrow, 0, vl);
        vbool16_t m_fa_gt0 = __riscv_vmsgt_vx_i32m2_b16(vfa, 0, vl);
        vbool16_t m_move = __riscv_vmand_mm_b16(m_nonzero, m_fa_gt0, vl);

        vint32m2_t vdest_row_i = __riscv_vadd_vx_i32m2(vfa, y, vl);
        vuint32m2_t vdest_row = __riscv_vreinterpret_v_i32m2_u32m2(vdest_row_i);
        vuint32m2_t vrow_off = __riscv_vmul_vx_u32m2(vdest_row, 5u, vl);
        vuint32m2_t velem = __riscv_vadd_vv_u32m2(vrow_off, vcol, vl);
        vuint32m2_t vbyte_off = __riscv_vmul_vx_u32m2(velem, 4u, vl);

        __riscv_vsuxei32_v_i32m2_m(m_move, (int32_t *)&m[0][0], vbyte_off, vrow, vl);
        __riscv_vse32_v_i32m2_m(m_move, (int32_t *)&m[y][0], vzero, vl);
    }
}
