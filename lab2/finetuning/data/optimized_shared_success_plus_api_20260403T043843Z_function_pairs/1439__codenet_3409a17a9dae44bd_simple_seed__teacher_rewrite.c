/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1439
 * Dataset record id: teacher::codenet_3409a17a9dae44bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_3409a17a9dae44bd_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(int n, double *restrict dp) {
    int i, j;
    int stride = n + 1;

    if (n < 0) return;

    for (j = 0; j <= n; j++) dp[j] = 0.0;
    for (i = 0; i <= n; i++) dp[i * stride] = 1.0;

    for (i = 1; i <= n; i++) {
        (void)i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(int n, double *restrict dp)
{
    int stride = n + 1;

    if (n < 0) return;

    {
        size_t remaining = (size_t)n + 1u;
        double *p = dp;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e64m1(remaining);
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(p, vz, vl);
            p += vl;
            remaining -= vl;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    {
        size_t remaining = (size_t)n + 1u;
        double *p = dp;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e64m1(remaining);
            vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
            __riscv_vsse64_v_f64m1(p, byte_stride, vone, vl);
            p += vl * (size_t)stride;
            remaining -= vl;
        }
    }
}
