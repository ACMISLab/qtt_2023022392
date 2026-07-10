/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2432
 * Dataset record id: teacher::codenet_5828ddc69942393a_simple_seed::grounded_direct_v1
 * sample_id: codenet_5828ddc69942393a_simple_seed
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
double dp_expected_successes_fp(const float *p, int n, float *dp){
    if(!p || !dp || n<=0){
        if(dp) dp[0]=1.0f;
        return 0.0;
    }
    dp[0]=1.0f;
    for(int i=1;i<=n;++i){
        dp[i]=0.0f;
        double pi=(double)p[i-1];
        double q=1.0-pi;
        for(int j=i;j>=1;--j){
            dp[j]=(float)(pi*(double)dp[j-1]+q*(double)dp[j]);
        }
        dp[0]=(float)(q*(double)dp[0]);
    }
    double res=0.0;
    for(int j=1;j<=n;++j) res+=(double)j*(double)dp[j];
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dp_expected_successes_fp(const float *p, int n, float *dp)
{
    if (!p || !dp || n <= 0) {
        if (dp)
            dp[0] = 1.0f;
        return 0.0;
    }

    dp[0] = 1.0f;

    for (int i = 1; i <= n; ++i) {
        dp[i] = 0.0f;

        double pi_d = (double)p[i - 1];
        double q_d = 1.0 - pi_d;

        int j = i;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)j);
            int start_prev = j - (int)vl;     // dp[start_prev .. j-1]
            int start_curr = start_prev + 1;  // dp[start_curr .. j]

            vfloat32m1_t vprev_f = __riscv_vle32_v_f32m1(dp + start_prev, vl);
            vfloat32m1_t vcurr_f = __riscv_vle32_v_f32m1(dp + start_curr, vl);

            vfloat64m2_t vprev = __riscv_vfwcvt_f_f_v_f64m2(vprev_f, vl);
            vfloat64m2_t vcurr = __riscv_vfwcvt_f_f_v_f64m2(vcurr_f, vl);

            vfloat64m2_t vout = __riscv_vfmul_vf_f64m2(vprev, pi_d, vl);
            vfloat64m2_t vtmp = __riscv_vfmul_vf_f64m2(vcurr, q_d, vl);
            vout = __riscv_vfadd_vv_f64m2(vout, vtmp, vl);

            vfloat32m1_t vout_f = __riscv_vfncvt_f_f_w_f32m1(vout, vl);
            __riscv_vse32_v_f32m1(dp + start_curr, vout_f, vl);

            j = start_prev;
        }

        dp[0] = (float)(q_d * (double)dp[0]);
    }

    double res = 0.0;
    for (int j = 1; j <= n; ++j)
        res += (double)j * (double)dp[j];
    return res;
}
