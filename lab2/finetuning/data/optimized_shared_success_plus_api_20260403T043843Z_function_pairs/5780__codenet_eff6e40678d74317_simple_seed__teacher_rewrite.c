/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5780
 * Dataset record id: teacher::codenet_eff6e40678d74317_simple_seed::grounded_direct_v1
 * sample_id: codenet_eff6e40678d74317_simple_seed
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
void flip_column_if_zero_majority(int r, int c, int linemap[r][c]) {
    for (int j = 0; j < c; j++) {
        int num0 = 0, num1 = 0;
        for (int k = 0; k < r; k++) {
            if (linemap[k][j]) num1++;
            else num0++;
        }
        if (num0 > num1) {
            for (int k = 0; k < r; k++) {
                linemap[k][j] = linemap[k][j] ? 0 : 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_column_if_zero_majority(int r, int c, int linemap[r][c])
{
    if (r <= 0 || c <= 0) return;

    for (int j = 0; j < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_sum1 = vzero;
        for (int k = 0; k < r; k++) {
            const int32_t *p = (const int32_t *)&linemap[k][j];
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t v_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_nz, vl);
            v_sum1 = __riscv_vadd_vv_i32m1(v_sum1, v_inc, vl);
        }

        const vint32m1_t vr = __riscv_vmv_v_x_i32m1((int32_t)r, vl);
        const vint32m1_t v_zeros = __riscv_vsub_vv_i32m1(vr, v_sum1, vl);
        vbool32_t m_flip = __riscv_vmslt_vv_i32m1_b32(v_sum1, v_zeros, vl);

        if (__riscv_vcpop_m_b32(m_flip, vl) != 0) {
            for (int k = 0; k < r; k++) {
                int32_t *p = (int32_t *)&linemap[k][j];
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                vint32m1_t v_new = __riscv_vmerge_vxm_i32m1(vzero, 1, m_zero, vl);
                v = __riscv_vmerge_vvm_i32m1(v, v_new, m_flip, vl);
                __riscv_vse32_v_i32m1(p, v, vl);
            }
        }

        j += (int)vl;
    }
}
