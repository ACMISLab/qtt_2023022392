/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7181
 * Dataset record id: teacher::codenet_5d09b660b13db877_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5d09b660b13db877_simple_seed
 * split: val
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
double codenet_simple_seed_fp_v1(double *restrict v, int n, int k) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        v[i] /= 2.0;
        sum += (i < k) ? v[i] : 0.0;
    }
    double maxSum = sum;
    return maxSum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(double *restrict v, int n, int k)
{
    if (n <= 0) {
        return 0.0;
    }

    int prefix = k;
    if (prefix < 0) prefix = 0;
    if (prefix > n) prefix = n;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    for (; i < prefix; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(prefix - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vl);
        vx = __riscv_vfmul_vf_f64m1(vx, 0.5, vl);
        __riscv_vse64_v_f64m1(v + i, vx, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
        i += (int)vl;
    }

    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vl);
        vx = __riscv_vfmul_vf_f64m1(vx, 0.5, vl);
        __riscv_vse64_v_f64m1(v + i, vx, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    return sum;
}
