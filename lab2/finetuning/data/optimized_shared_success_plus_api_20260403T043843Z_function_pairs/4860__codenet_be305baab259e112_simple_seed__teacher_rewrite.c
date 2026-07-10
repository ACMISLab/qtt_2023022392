/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4860
 * Dataset record id: teacher::codenet_be305baab259e112_simple_seed::grounded_direct_v1
 * sample_id: codenet_be305baab259e112_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict v, int n, double p) {
    extern double pow(double, double);

    int i;
    double d = 0.0;

    if (__builtin_isinf(p)) {
        for (i = 0; i < n; i++) {
            double x = (double)v[i];
            d = (x > d) ? x : d;
        }
    } else {
        for (i = 0; i < n; i++) {
            d += pow((double)v[i], p);
        }
        d = pow(d, 1.0 / p);
    }

    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict v, int n, double p)
{
double pow(double, double);

    int i = 0;
    double d = 0.0;

    if (n <= 0) {
        return 0.0;
    }

    if (__builtin_isinf(p)) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        for (; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vv = __riscv_vle32_v_f32m1(v + i, vl);
            vv = __riscv_vfmax_vf_f32m1(vv, 0.0f, vl);
            vmax = __riscv_vfmax_vv_f32m1(vmax, vv, vl);
            i += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vzero, vlmax);
        float maxv = __riscv_vfmv_f_s_f32m1_f32(vred);
        d = (double)maxv;
    } else {
        for (; i < n; ++i) {
            d += pow((double)v[i], p);
        }
        d = pow(d, 1.0 / p);
    }

    return d;
}
