/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1640
 * Dataset record id: teacher::codenet_3a8ea70c41da7e77_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a8ea70c41da7e77_simple_seed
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
double calc(const double *restrict a, const double *restrict b, int n) {
    double x = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        x += d * d;
    }
    return __builtin_sqrt(x);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double calc(const double *restrict a, const double *restrict b, int n)
{
    if (n <= 0) return __builtin_sqrt(0.0);

    const size_t len = (size_t)n;
    const size_t vl = __riscv_vsetvl_e64m1(len);

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    size_t i = 0;
    for (; i + vl <= len; i += vl) {
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(va, vb, vl);
        vfloat64m1_t vprod = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vprod, vl);
    }

    double tail_sum = 0.0;
    for (; i < len; ++i) {
        double d = a[i] - b[i];
        tail_sum += d * d;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vl);
    double x = __riscv_vfmv_f_s_f64m1_f64(vred) + tail_sum;
    return __builtin_sqrt(x);
}
