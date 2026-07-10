/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0819
 * Dataset record id: teacher::codenet_128150f9a606c25d_simple_seed::grounded_direct_v1
 * sample_id: codenet_128150f9a606c25d_simple_seed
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
double calcStdDev(const double *restrict S, int n) {
    if (n <= 0) return 0.0;

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += S[i];
    }
    const double m = sum / (double)n;

    double aa = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = S[i] - m;
        aa += d * d;
    }
    return sqrt(aa / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double calcStdDev(const double *restrict S, int n)
{
    if (n <= 0) return 0.0;

    const size_t vl_acc = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vl_acc);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(S + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vl_acc);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl_acc);
    vfloat64m1_t vred_sum = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vl_acc);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vred_sum, (size_t)1);
    const double m = sum / (double)n;

    vfloat64m1_t vsumsq = __riscv_vfmv_v_f_f64m1(0.0, vl_acc);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(S + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(v, m, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
        vsumsq = __riscv_vfadd_vv_f64m1(vsumsq, vsq, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vl_acc);
    vfloat64m1_t vred_sumsq = __riscv_vfredusum_vs_f64m1_f64m1(vsumsq, vzero, vl_acc);
    double aa = 0.0;
    __riscv_vse64_v_f64m1(&aa, vred_sumsq, (size_t)1);

    return __builtin_sqrt(aa / (double)n);
}
