/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6282
 * Dataset record id: teacher::codenet_e8c55ca14eba29c8_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e8c55ca14eba29c8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void simple_seed(int *restrict x, int L, int *restrict a, int *restrict i) {
    for (int p = 0; p < L - 1; ++p) {
        for (int q = 0; q < L - 1 - p; ++q) {
            int left = x[q];
            int right = x[q + 1];
            int swap = left > right;
            x[q] = swap ? right : left;
            x[q + 1] = swap ? left : right;
        }
    }

    int max = 0;
    int min = 0;
    int c = 1;
    for (int j = 0; j < L; ++j) {
        max += x[j] * c;
        min += x[L - j - 1] * c;
        c *= 10;
    }

    *a = max - min;
    (*i)++;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict x, int L, int *restrict a, int *restrict i)
{
    if (L > 1) {
        const ptrdiff_t stride = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(int));
        for (int p = 0; p < L - 1; ++p) {
            int start = p & 1;
            int pairs = (L - start) / 2;
            int q = 0;
            while (q < pairs) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - q));

                int32_t *base_l = (int32_t *)(x + start + 2 * q);
                int32_t *base_r = base_l + 1;

                vint32m1_t vleft = __riscv_vlse32_v_i32m1(base_l, stride, vl);
                vint32m1_t vright = __riscv_vlse32_v_i32m1(base_r, stride, vl);
                vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vleft, vright, vl);

                vint32m1_t vnew_l = __riscv_vmerge_vvm_i32m1(vleft, vright, m, vl);
                vint32m1_t vnew_r = __riscv_vmerge_vvm_i32m1(vright, vleft, m, vl);

                __riscv_vsse32_v_i32m1(base_l, stride, vnew_l, vl);
                __riscv_vsse32_v_i32m1(base_r, stride, vnew_r, vl);

                q += (int)vl;
            }
        }
    }

    int max = 0;
    int min = 0;
    int c = 1;
    for (int j = 0; j < L; ++j) {
        max += x[j] * c;
        min += x[L - j - 1] * c;
        c *= 10;
    }

    *a = max - min;
    (*i)++;
}
