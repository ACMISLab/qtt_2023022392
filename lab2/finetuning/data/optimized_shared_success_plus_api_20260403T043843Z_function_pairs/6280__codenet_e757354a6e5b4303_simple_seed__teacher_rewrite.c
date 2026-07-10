/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6280
 * Dataset record id: teacher::codenet_e757354a6e5b4303_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e757354a6e5b4303_simple_seed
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
int column_majority_sum(const int *s, int r, int c) {
    int sum = 0;
    for (int cj = 0; cj < c; ++cj) {
        int cnt_1 = 0;
        int cnt_m1 = 0;
        for (int ri = 0; ri < r; ++ri) {
            if (s[ri * c + cj] == 1) {
                cnt_1++;
            } else {
                cnt_m1++;
            }
        }
        sum += (cnt_1 > cnt_m1) ? cnt_1 : cnt_m1;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *s, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    int sum = 0;

    for (int cj0 = 0; cj0 < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - cj0));

        vint32m1_t vcnt_1 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcnt_m1 = __riscv_vmv_v_x_i32m1(0, vl);

        for (int ri = 0; ri < r; ++ri) {
            size_t idx = (size_t)ri * (size_t)c + (size_t)cj0;
            const int32_t *base = (const int32_t *)(s + idx);

            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vcnt_1 = __riscv_vadd_vx_i32m1_m(m1, vcnt_1, 1, vl);
            vcnt_m1 = __riscv_vadd_vx_i32m1_m(__riscv_vmnot_m_b32(m1, vl), vcnt_m1, 1, vl);
        }

        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt_1, vcnt_m1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(vred);

        cj0 += (int)vl;
    }

    return sum;
}
