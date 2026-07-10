/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7247
 * Dataset record id: teacher::codenet_2532c8cb86d46dc0_simple_seed::grounded_direct_v1
 * sample_id: codenet_2532c8cb86d46dc0_simple_seed
 * split: test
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
void apply_pattern_rows(const int *f, int *buf, int R, int C, unsigned long long pat) {
    for (int i = 0; i < R; ++i) {
        int flip = (i < 64) && ((pat & (1ULL << i)) != 0ULL);
        for (int j = 0; j < C; ++j) {
            int idx = i * C + j;
            int v = f[idx];
            buf[idx] = flip ? (v + 1) % 2 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_pattern_rows(const int *f, int *buf, int R, int C, unsigned long long pat)
{
    if (R <= 0 || C <= 0) return;

    const int32_t *src = (const int32_t *)f;
    int32_t *dst = (int32_t *)buf;

    for (int i = 0; i < R; ++i) {
        const size_t row_off = (size_t)i * (size_t)C;
        const int flip = (i < 64) && ((pat & (1ULL << i)) != 0ULL);

        size_t j = 0;
        if (!flip) {
            while (j < (size_t)C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)C - j);
                vint32m1_t v = __riscv_vle32_v_i32m1(src + row_off + j, vl);
                __riscv_vse32_v_i32m1(dst + row_off + j, v, vl);
                j += vl;
            }
        } else {
            while (j < (size_t)C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)C - j);

                vint32m1_t v = __riscv_vle32_v_i32m1(src + row_off + j, vl);
                vint32m1_t y = __riscv_vadd_vx_i32m1(v, 1, vl);

                vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(y, 0, vl);
                vint32m1_t yneg = __riscv_vneg_v_i32m1(y, vl);
                vint32m1_t abs_y = __riscv_vmerge_vvm_i32m1(y, yneg, neg, vl);

                vint32m1_t q_pos = __riscv_vsra_vx_i32m1(y, 1, vl);
                vint32m1_t half_abs = __riscv_vsra_vx_i32m1(abs_y, 1, vl);
                vint32m1_t q_neg = __riscv_vneg_v_i32m1(half_abs, vl);
                vint32m1_t q = __riscv_vmerge_vvm_i32m1(q_pos, q_neg, neg, vl);

                vint32m1_t q2 = __riscv_vsll_vx_i32m1(q, 1, vl);
                vint32m1_t r = __riscv_vsub_vv_i32m1(y, q2, vl);
                __riscv_vse32_v_i32m1(dst + row_off + j, r, vl);

                j += vl;
            }
        }
    }
}
