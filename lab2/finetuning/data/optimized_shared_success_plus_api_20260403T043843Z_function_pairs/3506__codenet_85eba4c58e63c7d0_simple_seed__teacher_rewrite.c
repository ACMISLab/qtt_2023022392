/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3506
 * Dataset record id: teacher::codenet_85eba4c58e63c7d0_simple_seed::grounded_direct_v1
 * sample_id: codenet_85eba4c58e63c7d0_simple_seed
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
double prob_more_heads(int n, const double *p, double *dp){
    if(n<=0) return 0.0;
    dp[0]=1.0;
    for(int i=0;i<n;i++){
        double pi=p[i];
        double q=1.0-pi;
        dp[i+1]=0.0;
        for(int j=i+1;j>0;j--){
            dp[j]=dp[j]*q+dp[j-1]*pi;
        }
        dp[0]*=q;
    }
    double ans=0.0;
    for(int j=n/2+1;j<=n;j++){
        ans+=dp[j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_more_heads(int n, const double *p, double *dp)
{
    if (n <= 0) return 0.0;

    dp[0] = 1.0;

    for (int i = 0; i < n; i++) {
        double pi = p[i];
        double q = 1.0 - pi;

        dp[i + 1] = 0.0;

        int j = i + 1;
        while (j > 0) {
            unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)j);
            int begin = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + begin, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + begin - 1, vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vcur, q, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, pi, vprev, vl);

            __riscv_vse64_v_f64m1(dp + begin, vout, vl);

            j -= (int)vl;
        }

        dp[0] *= q;
    }

    const int start = n / 2 + 1;
    if (start > n) {
        return 0.0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int j = start;
    int remaining = n - start + 1;
    while (remaining >= (int)vlmax) {
        vfloat64m1_t v = __riscv_vle64_v_f64m1(dp + j, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vlmax);
        j += (int)vlmax;
        remaining -= (int)vlmax;
    }
    double tail_sum = 0.0;
    for (int t = 0; t < remaining; ++t) {
        tail_sum += dp[j + t];
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred) + tail_sum;
}
