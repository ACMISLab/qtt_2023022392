/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0696
 * Dataset record id: teacher::codenet_0989803613d3c977_simple_seed::grounded_direct_v1
 * sample_id: codenet_0989803613d3c977_simple_seed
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
double digsum_fp(const float *restrict k, int n) {
    double ret = 0.0;
    for (int i = 0; i < n; ++i) {
        ret += (double)(k[i] - 48.0f);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double digsum_fp(const float *restrict k, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t idx = 0;
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vl);

    while (idx < (size_t)n) {
        vl = __riscv_vsetvl_e32m1((size_t)n - idx);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(k + idx, vl);
        vfloat32m1_t vd = __riscv_vfadd_vf_f32m1(vx, -48.0f, vl);
        vfloat64m2_t vdw = __riscv_vfwcvt_f_f_v_f64m2(vd, vl);
        vacc = __riscv_vfadd_vv_f64m2_tu(vacc, vacc, vdw, vl);
        idx += vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vl1);
    vl = __riscv_vsetvl_e64m2((size_t)n);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vinit, vl);

    double ret;
    __riscv_vse64_v_f64m1(&ret, vsum, vl1);
    return ret;
}
