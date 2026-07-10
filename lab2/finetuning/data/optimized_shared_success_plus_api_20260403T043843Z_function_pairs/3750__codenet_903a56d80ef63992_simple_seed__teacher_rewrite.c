/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3750
 * Dataset record id: teacher::codenet_903a56d80ef63992_simple_seed::grounded_direct_v1
 * sample_id: codenet_903a56d80ef63992_simple_seed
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
double rvv_seed_ub_trapz_smooth_fp(int T, float *restrict ub) {
    const int n = 2 * T;

    ub[0] = 0.0f;
    ub[n] = 0.0f;

    for (int x = 0; x < n; ++x) {
        const float cand = ub[x] + 1.0f;
        const float cur = ub[x + 1];
        ub[x + 1] = (cur < cand) ? cur : cand;
    }

    for (int x = n; x > 0; --x) {
        const float cand = ub[x] + 1.0f;
        const float cur = ub[x - 1];
        ub[x - 1] = (cur < cand) ? cur : cand;
    }

    double ans = 0.0;
    for (int x = 0; x < n; ++x) {
        ans += 0.5 * ((double)ub[x] + (double)ub[x + 1]);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_ub_trapz_smooth_fp(int T, float *restrict ub)
{
    const int n = 2 * T;

    ub[0] = 0.0f;
    ub[n] = 0.0f;

    for (int x = 0; x < n; ++x) {
        const float cand = ub[x] + 1.0f;
        const float cur = ub[x + 1];
        ub[x + 1] = (cur < cand) ? cur : cand;
    }

    for (int x = n; x > 0; --x) {
        const float cand = ub[x] + 1.0f;
        const float cur = ub[x - 1];
        ub[x - 1] = (cur < cand) ? cur : cand;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t v0 = __riscv_vle32_v_f32m1(ub + i, vl);
        vfloat32m1_t v1 = __riscv_vle32_v_f32m1(ub + i + 1, vl);
        vfloat32m1_t vs = __riscv_vfadd_vv_f32m1(v0, v1, vl);
        vfloat64m2_t vsd = __riscv_vfwcvt_f_f_v_f64m2(vs, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, vsd, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    return 0.5 * sum;
}
