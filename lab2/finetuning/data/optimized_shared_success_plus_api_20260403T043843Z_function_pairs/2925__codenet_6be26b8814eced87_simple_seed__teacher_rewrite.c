/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2925
 * Dataset record id: teacher::codenet_6be26b8814eced87_simple_seed::grounded_direct_v1
 * sample_id: codenet_6be26b8814eced87_simple_seed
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
double simple_seed_fp(const double *num, int n, int st, double a, double *dp){
    double sum = 0.0, cnt = 0.0, acc = 0.0;
    int active = 1;
    for(int i = st; i < n; ++i){
        double x = num[i];
        double new_sum = sum + x;
        double new_cnt = cnt + 1.0;
        double avg = new_sum / new_cnt;
        int ok = active & (avg <= a);
        sum = ok ? new_sum : sum;
        cnt = ok ? new_cnt : cnt;
        acc += ok ? (1.0 + ((i + 1 < n) ? dp[i + 1] : 0.0)) : 0.0;
        active = ok;
    }
    dp[st] = acc;
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp(const double *num, int n, int st, double a, double *dp)
{
    double sum = 0.0;
    double cnt = 0.0;

    int i = st;
    for (; i < n; ++i) {
        double new_sum = sum + num[i];
        double new_cnt = cnt + 1.0;
        double avg = new_sum / new_cnt;
        if (!(avg <= a)) {
            break;
        }
        sum = new_sum;
        cnt = new_cnt;
    }

    const int k = i - st;
    double acc = 0.0;
    if (k > 0) {
        int dp_count = k;
        int max_dp = n - st - 1;
        if (dp_count > max_dp) {
            dp_count = max_dp;
        }

        double dp_sum = 0.0;
        if (dp_count > 0) {
            const double *p = dp + (st + 1);
            int remain = dp_count;
            size_t vl = __riscv_vsetvl_e64m1((size_t)remain);
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

            int idx = 0;
            while (remain >= (int)vl) {
                vfloat64m1_t v = __riscv_vle64_v_f64m1(p + idx, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
                idx += (int)vl;
                remain -= (int)vl;
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
            vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vl);
            dp_sum = __riscv_vfmv_f_s_f64m1_f64(vred);

            for (int t = 0; t < remain; ++t) {
                dp_sum += p[idx + t];
            }
        }

        acc = (double)k + dp_sum;
    }

    dp[st] = acc;
    return acc;
}
