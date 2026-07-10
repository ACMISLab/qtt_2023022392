/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5853
 * Dataset record id: teacher::codenet_f62546eb6ef42650_simple_seed::grounded_direct_v1
 * sample_id: codenet_f62546eb6ef42650_simple_seed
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
double Minkp2(int n, const double *restrict x, const double *restrict y) {
    double dist = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = x[i] - y[i];
        dist += diff * diff;
    }
    return __builtin_sqrt(dist);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double Minkp2(int n, const double *restrict x, const double *restrict y)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t vl = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
    }

    double tail = 0.0;
    for (; i < n; ++i) {
        double diff = x[i] - y[i];
        tail += diff * diff;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
    double dist = 0.0;
    __riscv_vse64_v_f64m1(&dist, vred, 1);
    return __builtin_sqrt(dist + tail);
}
