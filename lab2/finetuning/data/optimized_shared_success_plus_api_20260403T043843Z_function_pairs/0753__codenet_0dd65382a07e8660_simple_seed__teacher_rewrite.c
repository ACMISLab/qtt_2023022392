/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0753
 * Dataset record id: teacher::codenet_0dd65382a07e8660_simple_seed::grounded_direct_v1
 * sample_id: codenet_0dd65382a07e8660_simple_seed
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
double avg_and_first_match_last(const double *v, int a, int *bgn_out) {
    int bgn = -1;
    if (a <= 0) {
        *bgn_out = -1;
        return 0.0;
    }
    double last = v[a - 1];
    double s = 0.0;
    for (int i = 0; i < a; ++i) {
        double x = v[i];
        s += x;
        if (bgn < 0 && x == last) bgn = i;
    }
    *bgn_out = bgn;
    return s / (double)a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double avg_and_first_match_last(const double *v, int a, int *bgn_out)
{
    int bgn = -1;
    if (a <= 0) {
        *bgn_out = -1;
        return 0.0;
    }

    const double last = v[a - 1];
    size_t n = (size_t)a;
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n; i += vlmax) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vlmax);

        if (bgn < 0) {
            vbool64_t m = __riscv_vmfeq_vf_f64m1_b64(vx, last, vlmax);
            long idx = __riscv_vfirst_m_b64(m, vlmax);
            if (idx >= 0) bgn = (int)i + (int)idx;
        }

        vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vlmax);
    }

    double tail_sum = 0.0;
    if (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vl);

        if (bgn < 0) {
            vbool64_t m = __riscv_vmfeq_vf_f64m1_b64(vx, last, vl);
            long idx = __riscv_vfirst_m_b64(m, vl);
            if (idx >= 0) bgn = (int)i + (int)idx;
        }

        vfloat64m1_t acc0 = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vx, acc0, vl);
        __riscv_vse64_v_f64m1(&tail_sum, vred, 1);
    }

    double s;
    {
        vfloat64m1_t acc0 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, acc0, vlmax);
        __riscv_vse64_v_f64m1(&s, vred, 1);
        s += tail_sum;
    }

    *bgn_out = bgn;
    return s / (double)a;
}
