/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5699
 * Dataset record id: teacher::codenet_e876178124db3176_simple_seed::grounded_direct_v1
 * sample_id: codenet_e876178124db3176_simple_seed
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
double kaizyou(const float *restrict a, int n) {
    double ans = 1.0;
    while (n > 0) {
        ans *= (double)a[n - 1];
        n--;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double kaizyou(const float *restrict a, int n)
{
    if (n <= 0) return 1.0;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vfloat64m2_t vprod = __riscv_vfmv_v_f_f64m2(1.0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));
        vfloat32m1_t vf = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(vf, vl);
        vprod = __riscv_vfmul_vv_f64m2_tu(vprod, vprod, vd, vl);
        i += (int)vl;
    }

    size_t vl = vlmax;
    while (vl > 1) {
        size_t half = (vl + 1) >> 1;
        size_t upper = vl - half;
        vfloat64m2_t vhigh = __riscv_vslidedown_vx_f64m2(vprod, half, vl);
        vprod = __riscv_vfmul_vv_f64m2_tu(vprod, vprod, vhigh, upper);
        vl = half;
    }

    double ans;
    __riscv_vse64_v_f64m2(&ans, vprod, __riscv_vsetvl_e64m2((size_t)1));
    return ans;
}
