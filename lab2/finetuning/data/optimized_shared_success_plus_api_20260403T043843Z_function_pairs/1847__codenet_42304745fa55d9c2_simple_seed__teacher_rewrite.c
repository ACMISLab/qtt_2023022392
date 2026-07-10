/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1847
 * Dataset record id: teacher::codenet_42304745fa55d9c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_42304745fa55d9c2_simple_seed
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
double pow_half_scale_apply(int n, int x, const double *restrict a, double *restrict y) {
    double res = 1.0;
    for (int i = 0; i < x; ++i) {
        res *= 0.5;
    }

    for (int i = 0; i < n; ++i) {
        y[i] = a[i] * res;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double pow_half_scale_apply(int n, int x, const double *restrict a, double *restrict y)
{
    double res = 1.0;
    for (int i = 0; i < x; ++i) {
        res *= 0.5;
    }

    int i = 0;
    const double *pa = a;
    double *py = y;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t va = __riscv_vle64_v_f64m1(pa, vl);
        vfloat64m1_t vy = __riscv_vfmul_vf_f64m1(va, res, vl);
        __riscv_vse64_v_f64m1(py, vy, vl);
        pa += vl;
        py += vl;
        i += (int)vl;
    }

    return res;
}
