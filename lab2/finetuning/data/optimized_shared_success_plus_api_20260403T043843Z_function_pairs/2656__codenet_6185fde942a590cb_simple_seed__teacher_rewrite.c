/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2656
 * Dataset record id: teacher::codenet_6185fde942a590cb_simple_seed::grounded_direct_v1
 * sample_id: codenet_6185fde942a590cb_simple_seed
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
double simple_seed(double *dp, const double *p, int n){
    if(n<=0) return 0.0;
    dp[0]=1.0;
    for(int j=1;j<=n;++j) dp[j]=0.0;
    int m=n/2+1;
    double res=0.0;
    for(int i=1;i<=n;++i){
        double pi=p[i];
        double q=1.0-pi;
        for(int j=i;j>=1;--j){
            dp[j]=pi*dp[j-1]+q*dp[j];
            if(i==n && j>=m) res+=dp[j];
        }
        dp[0]*=q;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(double *dp, const double *p, int n)
{
    if (n <= 0) return 0.0;

    dp[0] = 1.0;
    for (int j = 1; j <= n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - j));
        __riscv_vse64_v_f64m1(dp + j, __riscv_vfmv_v_f_f64m1(0.0, vl), vl);
        j += (int)vl;
    }

    int m = n / 2 + 1;
    double res = 0.0;

    for (int i = 1; i <= n; ++i) {
        double pi = p[i];
        double q = 1.0 - pi;

        int j = i;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int base = j - (int)vl;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + base + 1, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + base, vl);

            vfloat64m1_t v1 = __riscv_vfmul_vf_f64m1(vprev, pi, vl);
            vfloat64m1_t v2 = __riscv_vfmul_vf_f64m1(vcur, q, vl);
            vfloat64m1_t vout = __riscv_vfadd_vv_f64m1(v1, v2, vl);

            __riscv_vse64_v_f64m1(dp + base + 1, vout, vl);

            if (i == n && j >= m) {
                int kmin = base + 1;
                if (kmin < m) kmin = m;
                for (int k = j; k >= kmin; --k) res += dp[k];
            }

            j = base;
        }

        dp[0] *= q;
    }

    return res;
}
