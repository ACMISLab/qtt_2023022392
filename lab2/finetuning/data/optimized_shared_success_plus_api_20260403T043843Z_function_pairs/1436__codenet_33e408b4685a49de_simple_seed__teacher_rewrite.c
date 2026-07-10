/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1436
 * Dataset record id: teacher::codenet_33e408b4685a49de_simple_seed::grounded_direct_v1
 * sample_id: codenet_33e408b4685a49de_simple_seed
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
double simple_seed(const double *arr, int n, double *dp)
{
    dp[0] = 1.0;
    double ans = 0.0;
    for (int i = 0; i < n; ++i) {
        double p0 = 1.0 - arr[i];
        dp[i + 1] = dp[i] * p0;
        ans += dp[i + 1];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *arr, int n, double *dp)
{
    dp[0] = 1.0;
    if (n <= 0) {
        return 0.0;
    }

    double carry = 1.0;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t varr = __riscv_vle64_v_f64m1(arr + i, vl);
        vfloat64m1_t vneg = __riscv_vfmul_vf_f64m1(varr, -1.0, vl);
        vfloat64m1_t vp = __riscv_vfadd_vf_f64m1(vneg, 1.0, vl);

        vfloat64m1_t vscan = vp;
        if (vl > 1) {
            vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
            for (size_t shift = 1; shift < vl; shift <<= 1) {
                vfloat64m1_t vshift = __riscv_vslideup_vx_f64m1(vone, vscan, shift, vl);
                vscan = __riscv_vfmul_vv_f64m1(vscan, vshift, vl);
            }
        }

        vfloat64m1_t vdp = __riscv_vfmul_vf_f64m1(vscan, carry, vl);
        __riscv_vse64_v_f64m1(dp + i + 1, vdp, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, vdp, vl);

        carry = dp[i + (int)vl];
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vsum);
}
