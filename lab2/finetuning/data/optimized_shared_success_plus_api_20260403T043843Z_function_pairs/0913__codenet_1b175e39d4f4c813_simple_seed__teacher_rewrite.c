/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0913
 * Dataset record id: teacher::codenet_1b175e39d4f4c813_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b175e39d4f4c813_simple_seed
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
double exp_seed_fp_v1(int n, double *restrict v) {
    if (n < 0) return 0.0;
    double cached = v[n];
    if (cached != 0.0) return cached;

    double ans = 0.0;
    double inv = (n != 0) ? (1.0 / (double)n) : 0.0;

    for (int i = 1; i <= n; ++i) {
        double term = (double)i * inv;
        v[i - 1] = term;
        ans += term;
    }

    v[n] = ans;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double exp_seed_fp_v1(int n, double *restrict v)
{
    if (n < 0) return 0.0;
    double cached = v[n];
    if (cached != 0.0) return cached;

    double inv = (n != 0) ? (1.0 / (double)n) : 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vacc = vzero;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vfloat64m1_t vid_f = __riscv_vfcvt_f_xu_v_f64m1(vid, vl);
        vfloat64m1_t idx = __riscv_vfadd_vf_f64m1(vid_f, (double)(i + 1), vl);
        vfloat64m1_t term = __riscv_vfmul_vf_f64m1(idx, inv, vl);

        __riscv_vse64_v_f64m1(v + i, term, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, term, vl);

        i += (int)vl;
    }

    vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double ans = __riscv_vfmv_f_s_f64m1_f64(red);

    v[n] = ans;
    return ans;
}
