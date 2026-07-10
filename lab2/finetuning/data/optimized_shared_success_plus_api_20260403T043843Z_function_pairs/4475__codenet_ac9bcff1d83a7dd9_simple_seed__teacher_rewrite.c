/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4475
 * Dataset record id: teacher::codenet_ac9bcff1d83a7dd9_simple_seed::grounded_direct_v1
 * sample_id: codenet_ac9bcff1d83a7dd9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void coins(int n, const double *restrict a, double *restrict dp) {
    int m = n + 1;
    int total = m * m;
    for (int k = 0; k < total; ++k) {
        dp[k] = 0.0;
    }
    if (n >= 1) {
        dp[1 * m + 0] = 1.0 - a[1];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void coins(int n, const double *restrict a, double *restrict dp) {
    int m = n + 1;
    int total = m * m;

    if (total > 0) {
        size_t i = 0;
        while (i < (size_t)total) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)total - i);
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(dp + i, vz, vl);
            i += vl;
        }
    }

    if (n >= 1) {
        dp[1 * m + 0] = 1.0 - a[1];
    }
}
