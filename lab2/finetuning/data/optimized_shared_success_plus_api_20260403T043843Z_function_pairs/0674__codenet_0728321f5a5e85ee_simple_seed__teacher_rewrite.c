/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0674
 * Dataset record id: teacher::codenet_0728321f5a5e85ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_0728321f5a5e85ee_simple_seed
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
double mean_reciprocal_f64(const double *restrict x, int N)
{
    double ans = 0.0;

    for (int i = 0; i != N; ++i) {
        double tmp = 1.0 / x[i];
        ans += tmp;
    }

    ans /= (double)N;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double mean_reciprocal_f64(const double *restrict x, int N)
{
    double ans = 0.0;

    if (N > 0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)N);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int i = 0; i < N; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(N - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vrec = __riscv_vfrdiv_vf_f64m1(vx, 1.0, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vrec, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        ans = __riscv_vfmv_f_s_f64m1_f64(vred);
    } else {
        for (int i = 0; i != N; ++i) {
            double tmp = 1.0 / x[i];
            ans += tmp;
        }
    }

    ans /= (double)N;
    return ans;
}
