/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4478
 * Dataset record id: teacher::codenet_acc2ae62938e3211_simple_seed::grounded_direct_v1
 * sample_id: codenet_acc2ae62938e3211_simple_seed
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
double rvv_seed_maxv_smooth_min(double *restrict maxv, int Tsum) {
    int end = Tsum * 2 + 1;

    for (int i = 0; i < end + 1; ++i) {
        double a = maxv[i] + 0.5;
        double b = maxv[i + 1];
        maxv[i + 1] = (a < b) ? a : b;
    }

    for (int i = end; i >= 0; --i) {
        double a = maxv[i + 1] + 0.5;
        double b = maxv[i];
        maxv[i] = (a < b) ? a : b;
    }

    double ans = 0;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_maxv_smooth_min(double *restrict maxv, int Tsum)
{
    int end = Tsum * 2 + 1;
    if (end < 0) {
        double ans = 0.0;
        return ans;
    }

    int n1 = end + 1;          /* last updated index in forward pass */
    int i = 1;
    double carry = maxv[0];
    double inf = 1.0 / 0.0;

    while (i <= n1) {
        size_t remaining = (size_t)(n1 - i + 1);
        size_t vl = __riscv_vsetvl_e64m1(remaining);

        double x0 = maxv[i];
        double cand0 = carry + 0.5;
        maxv[i] = (cand0 < x0) ? cand0 : x0;

        vfloat64m1_t v = __riscv_vle64_v_f64m1((const double *)(maxv + i), vl);
        vfloat64m1_t vinf = __riscv_vfmv_v_f_f64m1(inf, vl);

        for (size_t off = 1; off < vl; off <<= 1) {
            vfloat64m1_t shifted = __riscv_vslideup_vx_f64m1(vinf, v, off, vl);
            shifted = __riscv_vfadd_vf_f64m1(shifted, 0.5 * (double)off, vl);
            v = __riscv_vfmin_vv_f64m1(v, shifted, vl);
        }

        __riscv_vse64_v_f64m1(maxv + i, v, vl);

        carry = maxv[i + (int)vl - 1];
        i += (int)vl;
    }

    int k = end;
    double carry_r = maxv[end + 1];

    while (k >= 0) {
        size_t remaining = (size_t)(k + 1);
        size_t vl = __riscv_vsetvl_e64m1(remaining);

        double y0 = maxv[k];
        double cand0 = carry_r + 0.5;
        maxv[k] = (cand0 < y0) ? cand0 : y0;

        vfloat64m1_t v = __riscv_vlse64_v_f64m1((const double *)(maxv + k), (ptrdiff_t)-8, vl);
        vfloat64m1_t vinf = __riscv_vfmv_v_f_f64m1(inf, vl);

        for (size_t off = 1; off < vl; off <<= 1) {
            vfloat64m1_t shifted = __riscv_vslideup_vx_f64m1(vinf, v, off, vl);
            shifted = __riscv_vfadd_vf_f64m1(shifted, 0.5 * (double)off, vl);
            v = __riscv_vfmin_vv_f64m1(v, shifted, vl);
        }

        __riscv_vsse64_v_f64m1(maxv + k, (ptrdiff_t)-8, v, vl);

        int start = k - (int)vl + 1;
        carry_r = maxv[start];
        k = start - 1;
    }

    double ans = 0.0;
    return ans;
}
