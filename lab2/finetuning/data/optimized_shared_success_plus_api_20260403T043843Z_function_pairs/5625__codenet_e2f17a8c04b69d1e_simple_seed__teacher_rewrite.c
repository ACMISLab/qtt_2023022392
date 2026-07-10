/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5625
 * Dataset record id: teacher::codenet_e2f17a8c04b69d1e_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2f17a8c04b69d1e_simple_seed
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
_Bool solve(int i, int j, int d, const double *restrict arr) {
    double sqrt(double);

    double ans = 0.0;
    size_t base_i = (size_t)i * (size_t)d;
    size_t base_j = (size_t)j * (size_t)d;

    for (int idx = 0; idx < d; ++idx) {
        double diff = arr[base_i + (size_t)idx] - arr[base_j + (size_t)idx];
        ans += diff * diff;
    }

    ans = sqrt(ans);
    int ans2 = (int)ans;
    return (_Bool)ans2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool solve(int i, int j, int d, const double *restrict arr)
{
    double sqrt(double);
    if (d <= 0) {
        return (_Bool)0;
    }

    size_t base_i = (size_t)i * (size_t)d;
    size_t base_j = (size_t)j * (size_t)d;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)d);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int idx = 0; idx < d; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(d - idx));
        const double *pi = arr + base_i + (size_t)idx;
        const double *pj = arr + base_j + (size_t)idx;

        vfloat64m1_t vi = __riscv_vle64_v_f64m1(pi, vl);
        vfloat64m1_t vj = __riscv_vle64_v_f64m1(pj, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vi, vj, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);

        idx += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);

    double ans;
    __riscv_vse64_v_f64m1(&ans, vred, (size_t)1);

    ans = sqrt(ans);
    int ans2 = (int)ans;
    return (_Bool)ans2;
}
