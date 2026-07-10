/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1417
 * Dataset record id: teacher::codenet_32c59cc48edbde2a_simple_seed::grounded_direct_v1
 * sample_id: codenet_32c59cc48edbde2a_simple_seed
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
double prob_more_than_half_heads(int n, const double *h, double *dp_prev, double *dp_cur) {
    if (n <= 0) return 0.0;

    __builtin_memset(dp_prev, 0, (unsigned long)(n + 1) * (unsigned long)sizeof(double));
    dp_prev[0] = 1.0;

    int reqd_h = n / 2 + 1;
    double res = 0.0;

    for (int i = 1; i <= n; ++i) {
        double hi = h[i];
        double ti = 1.0 - hi;
        __builtin_memset(dp_cur, 0, (unsigned long)(n + 1) * (unsigned long)sizeof(double));

        dp_cur[0] = ti * dp_prev[0];

        double last = (i == n) ? 1.0 : 0.0;
        for (int j = 1; j <= i; ++j) {
            double v = hi * dp_prev[j - 1] + ti * dp_prev[j];
            dp_cur[j] = v;
            res += ((j >= reqd_h) ? v : 0.0) * last;
        }

        double *tmp = dp_prev;
        dp_prev = dp_cur;
        dp_cur = tmp;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_more_than_half_heads(int n, const double *h, double *dp_prev, double *dp_cur)
{
    if (n <= 0) return 0.0;

    __builtin_memset(dp_prev, 0, (unsigned long)(n + 1) * (unsigned long)sizeof(double));
    __builtin_memset(dp_cur, 0, (unsigned long)(n + 1) * (unsigned long)sizeof(double));
    dp_prev[0] = 1.0;

    int reqd_h = n / 2 + 1;
    double res = 0.0;

    for (int i = 1; i <= n; ++i) {
        double hi = h[i];
        double ti = 1.0 - hi;

        dp_cur[0] = ti * dp_prev[0];

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j + 1));
            vfloat64m1_t vprev_jm1 = __riscv_vle64_v_f64m1(dp_prev + (j - 1), vl);
            vfloat64m1_t vprev_j = __riscv_vle64_v_f64m1(dp_prev + j, vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vprev_jm1, hi, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, ti, vprev_j, vl);

            __riscv_vse64_v_f64m1(dp_cur + j, vout, vl);
            j += (int)vl;
        }

        double *tmp = dp_prev;
        dp_prev = dp_cur;
        dp_cur = tmp;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - reqd_h + 1));
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int k = reqd_h;
    while (k <= n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - k + 1));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(dp_prev + k, vl);
        vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, v, vl);
        k += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    res = __riscv_vfmv_f_s_f64m1_f64(vred);

    return res;
}
