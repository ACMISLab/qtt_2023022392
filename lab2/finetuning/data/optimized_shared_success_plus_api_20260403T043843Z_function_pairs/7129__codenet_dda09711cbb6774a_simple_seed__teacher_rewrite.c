/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7129
 * Dataset record id: teacher::codenet_dda09711cbb6774a_simple_seed::grounded_direct_v1
 * sample_id: codenet_dda09711cbb6774a_simple_seed
 * split: val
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
void simple_seed_fp(int n, const double *restrict a, double *restrict dp)
{
    int stride = n + 1;

    for (int i = 0; i < n; ++i) {
        int base = i * stride;
        for (int j = 0; j <= n; ++j) {
            dp[base + j] = 0.0;
        }
    }

    if (n > 0) {
        dp[0] = 1.0 - a[0];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fp(int n, const double *restrict a, double *restrict dp)
{
    int stride = n + 1;

    for (int i = 0; i < n; ++i) {
        int base = i * stride;
        int j = 0;
        while (j < stride) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(stride - j));
            vfloat64m2_t vz = __riscv_vfmv_v_f_f64m2(0.0, vl);
            __riscv_vse64_v_f64m2(dp + base + j, vz, vl);
            j += (int)vl;
        }
    }

    if (n > 0) {
        dp[0] = 1.0 - a[0];
    }
}
