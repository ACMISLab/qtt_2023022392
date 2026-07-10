/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1881
 * Dataset record id: teacher::codenet_43533761e7b3c59d_variant_a::grounded_direct_v1
 * sample_id: codenet_43533761e7b3c59d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
long double build_stride_profile(const long double *src, int n, int stride, long double threshold, long double *profile) {
    if (src == 0 || profile == 0 || n <= 0 || stride <= 0) {
        return 0.0L;
    }

    long double max_val = src[0];
    for (int i = 0; i < n; ++i) {
        const long double *p = src + i * stride;
        long double v = *p;

        if (v > max_val) {
            max_val = v;
        }

        if (i == 0) {
            profile[i] = v;
        } else if (v >= threshold) {
            profile[i] = 0.6L * profile[i - 1] + 0.4L * v;
        } else {
            profile[i] = profile[i - 1] - 0.2L * (profile[i - 1] - v);
        }
    }

    long double selected_sum = 0.0L;
    long double gate = max_val * 0.5L;
    for (int i = 0; i < n; ++i) {
        if (profile[i] >= gate) {
            selected_sum += profile[i];
        } else {
            profile[i] = 0.0L;
        }
    }

    return selected_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long double build_stride_profile(const long double *src, int n, int stride, long double threshold, long double *profile)
{
    if (src == 0 || profile == 0 || n <= 0 || stride <= 0) {
        return 0.0L;
    }

    long double max_val = src[0];

    for (int i = 0; i < n; ++i) {
        long double v = src[(size_t)i * (size_t)stride];

        if (v > max_val) {
            max_val = v;
        }

        if (i == 0) {
            profile[i] = v;
        } else if (v >= threshold) {
            profile[i] = 0.6L * profile[i - 1] + 0.4L * v;
        } else {
            profile[i] = profile[i - 1] - 0.2L * (profile[i - 1] - v);
        }
    }

    long double gate = max_val * 0.5L;

#if __SIZEOF_LONG_DOUBLE__ == 8
    const double gate_d = (double)gate;
    double *profile_d = (double *)profile;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vp = __riscv_vle64_v_f64m1(profile_d + i, vl);

        vbool64_t mkeep = __riscv_vmfge_vf_f64m1_b64(vp, gate_d, vl);
        vacc = __riscv_vfadd_vv_f64m1_m(mkeep, vacc, vp, vl);

        vbool64_t mfail = __riscv_vmflt_vf_f64m1_b64(vp, gate_d, vl);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1_m(mfail, profile_d + i, vzero, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredsum_vs_f64m1_f64m1(vacc, vzero1, vlmax);
    double sum_d = 0.0;
    __riscv_vse64_v_f64m1(&sum_d, vred, 1);
    return (long double)sum_d;
#else
    long double selected_sum = 0.0L;
    for (int i = 0; i < n; ++i) {
        if (profile[i] >= gate) {
            selected_sum += profile[i];
        } else {
            profile[i] = 0.0L;
        }
    }
    return selected_sum;
#endif
}
