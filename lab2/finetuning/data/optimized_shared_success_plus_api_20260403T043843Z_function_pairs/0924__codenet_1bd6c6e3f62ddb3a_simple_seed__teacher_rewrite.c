/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0924
 * Dataset record id: teacher::codenet_1bd6c6e3f62ddb3a_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bd6c6e3f62ddb3a_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict a, int k)
{
    double ans = 0.0;
    for (int i = 0; i < k; ++i)
        ans += a[i];
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict a, int k)
{
    if (k <= 0)
        return 0.0;

    const size_t vl = __riscv_vsetvl_e64m1((size_t)k);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    int i = 0;
    for (; i + (int)vl <= k; i += (int)vl) {
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, va, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
    double ans = 0.0;
    __riscv_vse64_v_f64m1(&ans, vsum, 1);

    for (; i < k; ++i)
        ans += a[i];

    return ans;
}
