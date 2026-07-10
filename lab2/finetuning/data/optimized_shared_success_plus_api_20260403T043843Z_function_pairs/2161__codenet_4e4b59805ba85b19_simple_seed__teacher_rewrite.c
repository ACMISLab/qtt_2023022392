/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2161
 * Dataset record id: teacher::codenet_4e4b59805ba85b19_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e4b59805ba85b19_simple_seed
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
double simple_seed(const double *P, double *dp0, int n){
    if(!P||!dp0||n<=0) return 0.0;
    dp0[0]=1.0;
    double ans=0.0;
    int threshold=n/2+1;
    for(int i=1;i<=n;i++){
        double q=1.0-P[i];
        dp0[i]=q*dp0[i-1];
        ans+=(i>=threshold)?dp0[i]:0.0;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *P, double *dp0, int n)
{
    if (!P || !dp0 || n <= 0) return 0.0;

    dp0[0] = 1.0;
    int threshold = n / 2 + 1;

    double dp_prev = 1.0;
    for (int i = 1; i <= n; ++i) {
        dp_prev *= 1.0 - P[i];
        dp0[i] = dp_prev;
    }

    const int start = threshold;
    size_t count = (size_t)(n - start + 1);
    if ((int)count <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1(count);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    const double *p = dp0 + start;
    size_t idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e64m1(count - idx);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(p + idx, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
        idx += vl;
    }

    vlmax = __riscv_vsetvl_e64m1(count);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double ans = 0.0;
    __riscv_vse64_v_f64m1(&ans, vsum, 1);
    return ans;
}
