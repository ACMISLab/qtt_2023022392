/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1086
 * Dataset record id: teacher::codenet_26718639a85ab2e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_26718639a85ab2e5_simple_seed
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
int count_renzoku_ge3(const int (*restrict mas)[5], int rows) {
    int count = 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < 5; ++j) {
            int def = mas[i][j];
            int renzoku = 0;
            if (def != 0) {
                int first_diff = 5;
                for (int k = j + 1; k < 5; ++k) {
                    int diff = (def != mas[i][k]);
                    first_diff = (first_diff == 5 && diff) ? k : first_diff;
                }
                renzoku = (first_diff == 5) ? (5 - j) : (first_diff - j);
            }
            count += (renzoku >= 3);
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_renzoku_ge3(const int (*restrict mas)[5], int rows)
{
    if (rows <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)rows);
    ptrdiff_t row_stride = (ptrdiff_t)sizeof(mas[0]);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;

    int i = 0;
    for (; i + (int)vl <= rows; i += (int)vl) {
        const int *base = &mas[i][0];
        vint32m1_t c0 = __riscv_vlse32_v_i32m1(base + 0, row_stride, vl);
        vint32m1_t c1 = __riscv_vlse32_v_i32m1(base + 1, row_stride, vl);
        vint32m1_t c2 = __riscv_vlse32_v_i32m1(base + 2, row_stride, vl);
        vint32m1_t c3 = __riscv_vlse32_v_i32m1(base + 3, row_stride, vl);
        vint32m1_t c4 = __riscv_vlse32_v_i32m1(base + 4, row_stride, vl);

        vbool32_t cond0 = __riscv_vmsne_vx_i32m1_b32(c0, 0, vl);
        cond0 = __riscv_vmand_mm_b32(cond0, __riscv_vmseq_vv_i32m1_b32(c1, c0, vl), vl);
        cond0 = __riscv_vmand_mm_b32(cond0, __riscv_vmseq_vv_i32m1_b32(c2, c0, vl), vl);
        vacc = __riscv_vadd_vx_i32m1_m(cond0, vacc, 1, vl);

        vbool32_t cond1 = __riscv_vmsne_vx_i32m1_b32(c1, 0, vl);
        cond1 = __riscv_vmand_mm_b32(cond1, __riscv_vmseq_vv_i32m1_b32(c2, c1, vl), vl);
        cond1 = __riscv_vmand_mm_b32(cond1, __riscv_vmseq_vv_i32m1_b32(c3, c1, vl), vl);
        vacc = __riscv_vadd_vx_i32m1_m(cond1, vacc, 1, vl);

        vbool32_t cond2 = __riscv_vmsne_vx_i32m1_b32(c2, 0, vl);
        cond2 = __riscv_vmand_mm_b32(cond2, __riscv_vmseq_vv_i32m1_b32(c3, c2, vl), vl);
        cond2 = __riscv_vmand_mm_b32(cond2, __riscv_vmseq_vv_i32m1_b32(c4, c2, vl), vl);
        vacc = __riscv_vadd_vx_i32m1_m(cond2, vacc, 1, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int count = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < rows; ++i) {
        const int m0 = mas[i][0], m1 = mas[i][1], m2 = mas[i][2], m3 = mas[i][3], m4 = mas[i][4];
        count += (m0 != 0 && m1 == m0 && m2 == m0);
        count += (m1 != 0 && m2 == m1 && m3 == m1);
        count += (m2 != 0 && m3 == m2 && m4 == m2);
    }

    return count;
}
