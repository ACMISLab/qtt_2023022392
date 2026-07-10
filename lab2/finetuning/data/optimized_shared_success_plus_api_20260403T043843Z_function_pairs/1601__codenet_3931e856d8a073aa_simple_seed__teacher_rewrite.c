/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1601
 * Dataset record id: teacher::codenet_3931e856d8a073aa_simple_seed::grounded_direct_v1
 * sample_id: codenet_3931e856d8a073aa_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double coin_dp_total_prob(int n, const double *p, double *dp){
    if(n <= 0){
        dp[0] = 1.0;
        return 1.0;
    }
    dp[0] = 1.0;
    for(int j = 1; j <= n; ++j){
        double pj = p[j];
        dp[j] = 0.0;
        for(int i = j; i >= 1; --i){
            double prev = dp[i - 1];
            double cur = dp[i];
            dp[i] = cur * (1.0 - pj) + prev * pj;
        }
        dp[0] = dp[0] * (1.0 - pj);
    }
    double tot = 0.0;
    for(int i = 0; i <= n; ++i){
        tot += dp[i];
    }
    return tot;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double coin_dp_total_prob(int n, const double *p, double *dp)
{
    if (n <= 0) {
        dp[0] = 1.0;
        return 1.0;
    }

    dp[0] = 1.0;

    for (int j = 1; j <= n; ++j) {
        double pj = p[j];
        double one_minus = 1.0 - pj;

        dp[j] = 0.0;

        int i = j;
        while (i >= 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)i);
            int start = i - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + start, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + start - 1, vl);

            vfloat64m1_t vtmp = __riscv_vfmul_vf_f64m1(vcur, one_minus, vl);
            vfloat64m1_t vout = __riscv_vfmacc_vf_f64m1(vtmp, pj, vprev, vl);

            __riscv_vse64_v_f64m1(dp + start, vout, vl);
            i -= (int)vl;
        }

        dp[0] = dp[0] * one_minus;
    }

    double tot;
    {
        int count = n + 1;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int idx = 0;
        while (idx < count) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(count - idx));
            vfloat64m1_t vdp = __riscv_vle64_v_f64m1(dp + idx, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vdp, vl);
            idx += (int)vl;
        }

        __riscv_vsetvl_e64m1(vlmax);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        tot = __riscv_vfmv_f_s_f64m1_f64(vred);
    }
    return tot;
}
