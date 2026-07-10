/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5585
 * Dataset record id: teacher::codenet_dfdbaa022314d8e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_dfdbaa022314d8e5_simple_seed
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
double rvv_seed_mean_f64(const double *restrict ten, int n) {
    double gokei = 0.0;
    for (int i = 0; i < n; ++i) {
        gokei += ten[i];
    }
    double m = (n > 0) ? (gokei / (double)n) : 0.0;
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_mean_f64(const double *restrict ten, int n)
{
    if (n <= 0) return 0.0;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(ten + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double gokei = 0.0;
    __riscv_vse64_v_f64m1(&gokei, vred, 1);

    return gokei / (double)n;
}
