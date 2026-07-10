/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0754
 * Dataset record id: teacher::codenet_0dd6b8090cbc0247_simple_seed::grounded_direct_v1
 * sample_id: codenet_0dd6b8090cbc0247_simple_seed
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
void simple_seed(double *dst, const double *src, int n, double a, double b) {
    int i = 0;
    while (i < n) {
        double v = src[i];
        double t = v * a + b;
        dst[i] = (t > 0.0) ? t : 0.0;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(double *dst, const double *src, int n, double a, double b)
{
    if (n <= 0) {
        return;
    }

    size_t nsz = (size_t)n;
    size_t vlmax = __riscv_vsetvlmax_e64m1();

    size_t i = 0;
    for (; i + vlmax <= nsz; i += vlmax) {
        vfloat64m1_t v = __riscv_vle64_v_f64m1(src + i, vlmax);
        vfloat64m1_t t = __riscv_vfmul_vf_f64m1(v, a, vlmax);
        t = __riscv_vfadd_vf_f64m1(t, b, vlmax);
        t = __riscv_vfmax_vf_f64m1(t, 0.0, vlmax);
        __riscv_vse64_v_f64m1(dst + i, t, vlmax);
    }

    if (i < nsz) {
        size_t vl = __riscv_vsetvl_e64m1(nsz - i);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(src + i, vl);
        vfloat64m1_t t = __riscv_vfmul_vf_f64m1(v, a, vl);
        t = __riscv_vfadd_vf_f64m1(t, b, vl);
        t = __riscv_vfmax_vf_f64m1(t, 0.0, vl);
        __riscv_vse64_v_f64m1(dst + i, t, vl);
    }
}
