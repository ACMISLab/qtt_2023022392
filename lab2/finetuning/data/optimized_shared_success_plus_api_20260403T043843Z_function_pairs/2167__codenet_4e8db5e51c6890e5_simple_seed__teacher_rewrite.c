/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2167
 * Dataset record id: teacher::codenet_4e8db5e51c6890e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e8db5e51c6890e5_simple_seed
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
double rvv_variance_fp64(const double *restrict x, int n) {
    if (n <= 0) return 0.0;

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += x[i];
    }

    double avg = sum / (double)n;

    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = avg - x[i];
        acc += d * d;
    }

    return acc / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_variance_fp64(const double *restrict x, int n)
{
    if (n <= 0) return 0.0;

    size_t N = (size_t)n;
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= N; i += vlmax) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vlmax);
    }
    if (i < N) {
        size_t vl = __riscv_vsetvl_e64m1(N - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
    }
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vred);

    double avg = sum / (double)n;

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    i = 0;
    for (; i + vlmax <= N; i += vlmax) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, avg, vlmax);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vlmax);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vlmax);
    }
    if (i < N) {
        size_t vl = __riscv_vsetvl_e64m1(N - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, avg, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
    }

    vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double acc = __riscv_vfmv_f_s_f64m1_f64(vred);
    return acc / (double)n;
}
