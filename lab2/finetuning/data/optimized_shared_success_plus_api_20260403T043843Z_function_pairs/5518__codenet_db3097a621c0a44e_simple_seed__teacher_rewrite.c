/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5518
 * Dataset record id: teacher::codenet_db3097a621c0a44e_simple_seed::grounded_direct_v1
 * sample_id: codenet_db3097a621c0a44e_simple_seed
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
_Bool check(double x, const double *restrict a, int n, int k) {
    int ans = 0;
    for (int i = 1; i <= n; ++i) {
        ans += (int)(a[i] / x);
    }
    return ans <= k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool check(double x, const double *restrict a, int n, int k)
{
    if (n <= 0) {
        return 0 <= k;
    }

    const double *p = a + 1;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    size_t n_u = (size_t)n;
    size_t vec_n = n_u - (n_u % vlmax);
    for (size_t i = 0; i < vec_n; i += vlmax) {
        vfloat64m1_t va = __riscv_vle64_v_f64m1(p + i, vlmax);
        vfloat64m1_t vq = __riscv_vfdiv_vf_f64m1(va, x, vlmax);
        vint64m1_t vi = __riscv_vfcvt_rtz_x_f_v_i64m1(vq, vlmax);
        vsum = __riscv_vadd_vv_i64m1(vsum, vi, vlmax);
    }

    vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero_i, vlmax);
    int64_t total = 0;
    __riscv_vse64_v_i64m1(&total, vred, 1);

    for (size_t i = vec_n; i < n_u; ++i) {
        total += (int64_t)(int)(p[i] / x);
    }

    int ans = (int)total;
    return ans <= k;
}
