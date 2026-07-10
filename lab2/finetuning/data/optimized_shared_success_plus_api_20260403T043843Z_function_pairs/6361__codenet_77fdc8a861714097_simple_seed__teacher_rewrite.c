/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6361
 * Dataset record id: teacher::codenet_77fdc8a861714097_simple_seed::skeleton_first_v1
 * sample_id: codenet_77fdc8a861714097_simple_seed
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
double rvv_simple_seed_fp_v1(double *restrict vMax, int TSum)
{
    for (int t = 1; t <= TSum; ++t) {
        double a = vMax[t - 1] + 0.5;
        double b = vMax[t];
        vMax[t] = (a < b) ? a : b;
    }

    for (int t = TSum - 1; t >= 0; --t) {
        double a = vMax[t + 1] + 0.5;
        double b = vMax[t];
        vMax[t] = (a < b) ? a : b;
    }

    double ans = 0.0;
    for (int t = 0; t <= TSum; ++t) {
        ans += vMax[t];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(double *restrict vMax, int TSum)
{
    if (TSum < 0) {
        return 0.0;
    }

    for (int t = 1; t <= TSum; ++t) {
        double a = vMax[t - 1] + 0.5;
        double b = vMax[t];
        vMax[t] = (a < b) ? a : b;
    }

    for (int t = TSum - 1; t >= 0; --t) {
        double a = vMax[t + 1] + 0.5;
        double b = vMax[t];
        vMax[t] = (a < b) ? a : b;
    }

    double ans = 0.0;
    int n = TSum + 1;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        int i = 0;
        while (n - i >= (int)vlmax) {
            vfloat64m1_t v = __riscv_vle64_v_f64m1(vMax + i, vlmax);
            vacc = __riscv_vfadd_vv_f64m1(vacc, v, vlmax);
            i += (int)vlmax;
        }
        {
            vfloat64m1_t z = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t r = __riscv_vfredusum_vs_f64m1_f64m1(vacc, z, vlmax);
            ans = __riscv_vfmv_f_s_f64m1_f64(r);
        }
        for (; i < n; ++i) {
            ans += vMax[i];
        }
    }

    return ans;
}
