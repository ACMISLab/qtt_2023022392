/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1771
 * Dataset record id: teacher::codenet_3f473621fcb31fed_simple_seed::grounded_direct_v1
 * sample_id: codenet_3f473621fcb31fed_simple_seed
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
double simple_seed(const double *ar, int n, double *dp){
    if(n<=0) return 0.0;
    dp[0]=1.0;
    double ans=0.0;
    int threshold=n/2+1;
    for(int i=0;i<n;i++){
        double p=ar[i];
        double q=1.0-p;
        int jmax=i+1;
        if(jmax>2999) jmax=2999;
        dp[jmax]=0.0;
        for(int j=jmax;j>=1;j--){
            dp[j]=dp[j]*q+dp[j-1]*p;
            if(i==n-1 && j>=threshold) ans+=dp[j];
        }
        dp[0]*=q;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *ar, int n, double *dp)
{
    if (n <= 0) return 0.0;

    dp[0] = 1.0;

    for (int i = 0; i < n; ++i) {
        double p = ar[i];
        double q = 1.0 - p;

        int jmax = i + 1;
        if (jmax > 2999) jmax = 2999;

        dp[jmax] = 0.0;

        int j = jmax;
        while (j >= 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + start, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + start - 1, vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vcur, q, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, p, vprev, vl);

            __riscv_vse64_v_f64m1(dp + start, vout, vl);

            j = start - 1;
        }

        dp[0] *= q;
    }

    int end = n;
    if (end > 2999) end = 2999;

    int threshold = n / 2 + 1;
    if (threshold < 1) threshold = 1;
    if (threshold > end) return 0.0;

    size_t count = (size_t)(end - threshold + 1);
    size_t vlmax = __riscv_vsetvl_e64m1(count);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int idx = threshold;
    while (idx <= end) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(end - idx + 1));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(dp + idx, vl);
        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, v, vl);
        idx += (int)vl;
    }

    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
    double ans = 0.0;
    __riscv_vse64_v_f64m1(&ans, vsum, 1);
    return ans;
}
