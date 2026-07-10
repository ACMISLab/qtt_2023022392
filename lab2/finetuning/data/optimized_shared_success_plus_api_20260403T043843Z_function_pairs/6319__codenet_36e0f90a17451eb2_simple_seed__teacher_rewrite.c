/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6319
 * Dataset record id: teacher::codenet_36e0f90a17451eb2_simple_seed::skeleton_first_v1
 * sample_id: codenet_36e0f90a17451eb2_simple_seed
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
char *Ascending(char *restrict s, int n) {
    for (int j = 0; j < n - 1; ++j) {
        for (int i = 0; i < n - 1; ++i) {
            char a = s[i];
            char b = s[i + 1];
            int swap = a > b;
            s[i] = swap ? b : a;
            s[i + 1] = swap ? a : b;
        }
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *Ascending(char *restrict s, int n)
{
    if (n <= 1) {
        return s;
    }

    for (int pass = 0; pass < n - 1; ++pass) {
        int i = pass & 1;
        while (i + 1 < n) {
            int remaining_pairs = ((n - 2 - i) >> 1) + 1;
            size_t vl = __riscv_vsetvl_e8m1((size_t)remaining_pairs);

            const int8_t *base0 = (const int8_t *)(s + i);
            const int8_t *base1 = (const int8_t *)(s + i + 1);
            vint8m1_t va = __riscv_vlse8_v_i8m1(base0, (ptrdiff_t)2, vl);
            vint8m1_t vb = __riscv_vlse8_v_i8m1(base1, (ptrdiff_t)2, vl);

            vint8m1_t vmin = __riscv_vmin_vv_i8m1(va, vb, vl);
            vint8m1_t vmax = __riscv_vmax_vv_i8m1(va, vb, vl);

            __riscv_vsse8_v_i8m1((int8_t *)(s + i), (ptrdiff_t)2, vmin, vl);
            __riscv_vsse8_v_i8m1((int8_t *)(s + i + 1), (ptrdiff_t)2, vmax, vl);

            i += (int)(2 * (int)vl);
        }
    }

    return s;
}
