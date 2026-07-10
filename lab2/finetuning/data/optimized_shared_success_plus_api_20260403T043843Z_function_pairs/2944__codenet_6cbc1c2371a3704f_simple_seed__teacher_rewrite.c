/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2944
 * Dataset record id: teacher::codenet_6cbc1c2371a3704f_simple_seed::grounded_direct_v1
 * sample_id: codenet_6cbc1c2371a3704f_simple_seed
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
double simple_seed_fp(double *dst, const double *src, int n, double bias) {
    if (!dst || !src || n <= 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = src[i];
        double ax = (x < 0.0) ? -x : x;
        double y = x / (ax + bias);
        dst[i] = y;
        sum += y;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp(double *dst, const double *src, int n, double bias)
{
    if (!dst || !src || n <= 0)
        return 0.0;

    if (dst != src) {
        const double *src_end = src + n;
        double *dst_end = dst + n;
        if ((dst < (double *)src_end) && (dst_end > (double *)src)) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i) {
                double x = src[i];
                double ax = (x < 0.0) ? -x : x;
                double y = x / (ax + bias);
                dst[i] = y;
                sum += y;
            }
            return sum;
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(src + i, vl);
        vfloat64m1_t vax = __riscv_vfabs_v_f64m1(vx, vl);
        vfloat64m1_t vden = __riscv_vfadd_vf_f64m1(vax, bias, vl);
        vfloat64m1_t vy = __riscv_vfdiv_vv_f64m1(vx, vden, vl);
        __riscv_vse64_v_f64m1(dst + i, vy, vl);
        vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, vy, vl);

        i += (int)vl;
    }
    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vinit, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vres);
    return sum;
}
