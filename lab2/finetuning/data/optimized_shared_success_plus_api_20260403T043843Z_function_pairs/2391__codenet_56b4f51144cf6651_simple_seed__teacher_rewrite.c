/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2391
 * Dataset record id: teacher::codenet_56b4f51144cf6651_simple_seed::grounded_direct_v1
 * sample_id: codenet_56b4f51144cf6651_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
double sum_tail_dp_row(int n, const double dp[restrict][n + 1]) {
    double ans = 0.0;
    const int start = (n + 1) / 2;
    for (int i = start; i <= n; ++i) {
        ans += dp[n][i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sum_tail_dp_row(int n, const double dp[restrict][n + 1])
{
    const int start = (n + 1) / 2;
    const double *row = dp[n];
    int remaining = n - start + 1;
    if (remaining <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)remaining);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = start;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(row + i, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
        i += (int)vl;
        remaining -= (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);

    double ans = 0.0;
    __riscv_vse64_v_f64m1(&ans, red, 1);
    return ans;
}
