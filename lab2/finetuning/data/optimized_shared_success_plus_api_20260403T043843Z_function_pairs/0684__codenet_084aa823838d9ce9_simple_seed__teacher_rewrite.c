/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0684
 * Dataset record id: teacher::codenet_084aa823838d9ce9_simple_seed::grounded_direct_v1
 * sample_id: codenet_084aa823838d9ce9_simple_seed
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
double rvv_seed_lp_distance_f32(const float *restrict vx, const float *restrict vy, int n, double p)
{
    double sum = 0.0;
    double power = 1.0 / p;

    for (int i = 0; i < n; ++i) {
        double diff = (double)vx[i] - (double)vy[i];
        sum += pow(fabs(diff), p);
    }

    return pow(sum, power);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_lp_distance_f32(const float *restrict vx, const float *restrict vy, int n, double p)
{
    double sum = 0.0;
    double power = 1.0 / p;

    if (n <= 0) {
        return pow(sum, power);
    }

    if (p == 1.0 || p == 2.0) {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
        vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));
            vfloat32m1_t vxv = __riscv_vle32_v_f32m1(vx + i, vl);
            vfloat32m1_t vyv = __riscv_vle32_v_f32m1(vy + i, vl);

            vfloat64m2_t vxd = __riscv_vfwcvt_f_f_v_f64m2(vxv, vl);
            vfloat64m2_t vyd = __riscv_vfwcvt_f_f_v_f64m2(vyv, vl);
            vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(vxd, vyd, vl);

            if (p == 1.0) {
                vdiff = __riscv_vfabs_v_f64m2(vdiff, vl);
            } else {
                vdiff = __riscv_vfmul_vv_f64m2(vdiff, vdiff, vl);
            }

            vsum = __riscv_vfadd_vv_f64m2(vsum, vdiff, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f64m1_f64(vres);
        return pow(sum, power);
    }

    for (int i = 0; i < n; ++i) {
        double diff = (double)vx[i] - (double)vy[i];
        sum += pow(fabs(diff), p);
    }

    return pow(sum, power);
}
