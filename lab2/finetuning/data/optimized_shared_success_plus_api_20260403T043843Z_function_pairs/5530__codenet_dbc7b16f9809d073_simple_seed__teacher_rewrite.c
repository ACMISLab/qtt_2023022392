/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5530
 * Dataset record id: teacher::codenet_dbc7b16f9809d073_simple_seed::grounded_direct_v1
 * sample_id: codenet_dbc7b16f9809d073_simple_seed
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
double rvv_seed_sum_squared_deviation_f32(const float *restrict s, int n)
{
    if (n <= 0) return 0.0;

    double S = 0.0;
    double D = 0.0;

    for (int i = 0; i < n; ++i) S += (double)s[i];

    double m = S / (double)n;

    for (int i = 0; i < n; ++i) {
        double x = (double)s[i] - m;
        D += x * x;
    }

    return D;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_sum_squared_deviation_f32(const float *restrict s, int n)
{
    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vsum_acc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vs = __riscv_vle32_v_f32m1(s + i, vl);
        vfloat64m2_t vs64 = __riscv_vfwcvt_f_f_v_f64m2(vs, vl);
        vsum_acc = __riscv_vfadd_vv_f64m2(vsum_acc, vs64, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vsum1 = __riscv_vfredusum_vs_f64m2_f64m1(vsum_acc, vzero1, vlmax);
    double S = __riscv_vfmv_f_s_f64m1_f64(vsum1);

    double m = S / (double)n;

    vfloat64m2_t vmean = __riscv_vfmv_v_f_f64m2(m, vlmax);
    vfloat64m2_t vdev_acc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vs = __riscv_vle32_v_f32m1(s + i, vl);
        vfloat64m2_t vs64 = __riscv_vfwcvt_f_f_v_f64m2(vs, vl);
        vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(vs64, vmean, vl);
        vdev_acc = __riscv_vfmacc_vv_f64m2(vdev_acc, vdiff, vdiff, vl);
        i += (int)vl;
    }
    vfloat64m1_t vdev1 = __riscv_vfredusum_vs_f64m2_f64m1(vdev_acc, vzero1, vlmax);
    double D = __riscv_vfmv_f_s_f64m1_f64(vdev1);

    return D;
}
