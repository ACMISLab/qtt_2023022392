/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5784
 * Dataset record id: teacher::codenet_f05dbffc4f01f396_simple_seed::grounded_direct_v1
 * sample_id: codenet_f05dbffc4f01f396_simple_seed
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
double prob_at_most_one_success(const double *p, int n){
    if(n<=0) return 1.0;
    double dp0=1.0, dp1=0.0;
    for(int i=0;i<n;i++){
        double pi=p[i];
        double q=1.0-pi;
        double new_dp1=pi*dp0+q*dp1;
        double new_dp0=q*dp0;
        dp0=new_dp0;
        dp1=new_dp1;
    }
    double sum=dp0+dp1;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_at_most_one_success(const double *p, int n)
{
    if (n <= 0) return 1.0;

    double A[n];
    double B[n];

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vp = __riscv_vle64_v_f64m1(p + i, vl);
        vfloat64m1_t vq = __riscv_vfrsub_vf_f64m1(vp, 1.0, vl);
        __riscv_vse64_v_f64m1(A + i, vq, vl);
        __riscv_vse64_v_f64m1(B + i, vp, vl);
        i += (int)vl;
    }

    ptrdiff_t stride2 = (ptrdiff_t)(2 * sizeof(double));
    int len = n;
    while (len > 1) {
        int pair_count = len >> 1;
        int has_tail = len & 1;

        int j = 0;
        while (j < pair_count) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(pair_count - j));

            vfloat64m1_t A0 = __riscv_vlse64_v_f64m1(A + 2 * j, stride2, vl);
            vfloat64m1_t A1 = __riscv_vlse64_v_f64m1(A + 2 * j + 1, stride2, vl);
            vfloat64m1_t B0 = __riscv_vlse64_v_f64m1(B + 2 * j, stride2, vl);
            vfloat64m1_t B1 = __riscv_vlse64_v_f64m1(B + 2 * j + 1, stride2, vl);

            vfloat64m1_t Aout = __riscv_vfmul_vv_f64m1(A1, A0, vl);

            vfloat64m1_t t0 = __riscv_vfmul_vv_f64m1(A1, B0, vl);
            vfloat64m1_t t1 = __riscv_vfmul_vv_f64m1(B1, A0, vl);
            vfloat64m1_t Bout = __riscv_vfadd_vv_f64m1(t0, t1, vl);

            __riscv_vse64_v_f64m1(A + j, Aout, vl);
            __riscv_vse64_v_f64m1(B + j, Bout, vl);

            j += (int)vl;
        }

        if (has_tail) {
            A[pair_count] = A[len - 1];
            B[pair_count] = B[len - 1];
            len = pair_count + 1;
        } else {
            len = pair_count;
        }
    }

    return A[0] + B[0];
}
