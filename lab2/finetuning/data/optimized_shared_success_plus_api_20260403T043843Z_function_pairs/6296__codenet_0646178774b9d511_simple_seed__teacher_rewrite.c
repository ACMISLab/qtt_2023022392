/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6296
 * Dataset record id: teacher::codenet_0646178774b9d511_simple_seed::skeleton_first_v1
 * sample_id: codenet_0646178774b9d511_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double dp_zero_prefix_sum(int n, const double *p, double *dp0) {
    double prev = 1.0;
    double ans = 0.0;
    for (int i = 1; i <= n; ++i) {
        double q = 1.0 - p[i];
        prev *= q;
        dp0[i] = prev;
        ans += prev;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dp_zero_prefix_sum(int n, const double *p, double *dp0)
{
    if (n <= 0) return 0.0;

    double prev = 1.0;
    for (int i = 1; i <= n; ++i) {
        prev *= (1.0 - p[i]);
        dp0[i] = prev;
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 1;
    while (i <= n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i + 1));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(dp0 + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double ans = 0.0;
    __riscv_vse64_v_f64m1(&ans, vred, 1);
    return ans;
}
