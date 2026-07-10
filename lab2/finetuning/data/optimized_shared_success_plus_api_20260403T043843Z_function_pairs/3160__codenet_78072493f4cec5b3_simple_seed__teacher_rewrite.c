/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3160
 * Dataset record id: teacher::codenet_78072493f4cec5b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_78072493f4cec5b3_simple_seed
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
void bubble_sort_int(int *restrict c, int nc) {
    for (int i = nc - 1; i > 0; --i) {
        for (int j = 0; j < i; ++j) {
            int a = c[j];
            int b = c[j + 1];
            int gt = (a > b);
            c[j] = gt ? b : a;
            c[j + 1] = gt ? a : b;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bubble_sort_int(int *restrict c, int nc)
{
    if (nc <= 1) return;

    int32_t *base = (int32_t *)c;
    const ptrdiff_t stride = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(int32_t));

    for (int phase = 0; phase < nc; ++phase) {
        int start = phase & 1;
        size_t pair_count = (size_t)((nc - start) >> 1);
        size_t pair_index = 0;

        while (pair_index < pair_count) {
            size_t vl = __riscv_vsetvl_e32m1(pair_count - pair_index);

            int32_t *pe = base + start + (ptrdiff_t)(pair_index * 2);
            int32_t *po = pe + 1;

            vint32m1_t ve = __riscv_vlse32_v_i32m1(pe, stride, vl);
            vint32m1_t vo = __riscv_vlse32_v_i32m1(po, stride, vl);

            vint32m1_t vmin = __riscv_vmin_vv_i32m1(ve, vo, vl);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(ve, vo, vl);

            __riscv_vsse32_v_i32m1(pe, stride, vmin, vl);
            __riscv_vsse32_v_i32m1(po, stride, vmax, vl);

            pair_index += vl;
        }
    }
}
