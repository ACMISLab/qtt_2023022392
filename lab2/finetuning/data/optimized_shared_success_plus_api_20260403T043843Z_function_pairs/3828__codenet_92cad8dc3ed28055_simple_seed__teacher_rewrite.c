/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3828
 * Dataset record id: teacher::codenet_92cad8dc3ed28055_simple_seed::grounded_direct_v1
 * sample_id: codenet_92cad8dc3ed28055_simple_seed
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
double rvv_seed_stddev_f32(const float *restrict nums, int n, double s1)
{
    double ave = s1 / (double)n;

    double s2 = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)nums[i] - ave;
        s2 += d * d;
    }
    return sqrt(s2 / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_stddev_f32(const float *restrict nums, int n, double s1)
{
    double ave = s1 / (double)n;
    if (n == 0) {
        return sqrt(0.0 / (double)n);
    }

    size_t vlmax = __riscv_vsetvl_e64m8((size_t)n);
    vfloat64m8_t vacc = __riscv_vfmv_v_f_f64m8(0.0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vfloat32m4_t vx32 = __riscv_vle32_v_f32m4(nums + i, vlmax);
        vfloat64m8_t vx = __riscv_vfwcvt_f_f_v_f64m8(vx32, vlmax);
        vfloat64m8_t vd = __riscv_vfadd_vf_f64m8(vx, -ave, vlmax);
        vfloat64m8_t vsq = __riscv_vfmul_vv_f64m8(vd, vd, vlmax);
        vacc = __riscv_vfadd_vv_f64m8(vacc, vsq, vlmax);
    }

    double s2 = 0.0;
    {
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m8_f64m1(vacc, vzero, vlmax);
        s2 = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    for (; i < n; ++i) {
        double d = (double)nums[i] - ave;
        s2 += d * d;
    }

    return sqrt(s2 / (double)n);
}
