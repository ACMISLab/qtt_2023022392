/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3248
 * Dataset record id: teacher::codenet_7adaedb32f570ba8_simple_seed::grounded_direct_v1
 * sample_id: codenet_7adaedb32f570ba8_simple_seed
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
double stdev(const double *restrict scores, int n) {
    extern double sqrt(double);

    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += scores[i];
    double mean = sum / (double)n;

    double sse = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = scores[i] - mean;
        sse += d * d;
    }

    return sqrt(sse / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double stdev(const double *restrict scores, int n)
{
    double sqrt(double);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(scores + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum_red = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vsum_red, (size_t)1);

    double mean = sum / (double)n;

    vfloat64m1_t vsse = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(scores + i, vl);
        vfloat64m1_t vd = __riscv_vfadd_vf_f64m1(vx, -mean, vl);
        vfloat64m1_t vdd = __riscv_vfmul_vv_f64m1(vd, vd, vl);
        vsse = __riscv_vfadd_vv_f64m1(vsse, vdd, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vsse_red = __riscv_vfredusum_vs_f64m1_f64m1(vsse, vzero, vlmax);
    double sse = 0.0;
    __riscv_vse64_v_f64m1(&sse, vsse_red, (size_t)1);

    return sqrt(sse / (double)n);
}
