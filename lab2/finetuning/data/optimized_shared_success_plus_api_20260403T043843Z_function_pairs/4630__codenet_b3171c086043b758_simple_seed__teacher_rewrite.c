/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4630
 * Dataset record id: teacher::codenet_b3171c086043b758_simple_seed::grounded_direct_v1
 * sample_id: codenet_b3171c086043b758_simple_seed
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
void split_array_halves(const int *restrict a, int *restrict a1, int *restrict a2, int n) {
    int half = n / 2;
    for (int i = 0; i < half; ++i) {
        a1[i] = a[i];
    }
    for (int i = half; i < n; ++i) {
        a2[i - half] = a[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_array_halves(const int *restrict a, int *restrict a1, int *restrict a2, int n)
{
    int half = n / 2;

    const int *src = a;
    int *dst = a1;
    int remaining = half;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
        __riscv_vse32_v_i32m1(dst, v, vl);
        int chunk = (int)vl;
        src += chunk;
        dst += chunk;
        remaining -= chunk;
    }

    src = a + half;
    dst = a2;
    remaining = n - half;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
        __riscv_vse32_v_i32m1(dst, v, vl);
        int chunk = (int)vl;
        src += chunk;
        dst += chunk;
        remaining -= chunk;
    }
}
