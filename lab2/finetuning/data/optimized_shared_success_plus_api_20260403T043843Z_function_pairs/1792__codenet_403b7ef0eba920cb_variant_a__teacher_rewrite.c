/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1792
 * Dataset record id: teacher::codenet_403b7ef0eba920cb_variant_a::grounded_direct_v1
 * sample_id: codenet_403b7ef0eba920cb_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int parity_stride_dp(const int *a, int n, int stride, int *dp, unsigned char *flag)
{
    int i;
    int total = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    dp[0] = 1 + a[0];
    flag[0] = 1;

    if (n > 1) {
        dp[1] = 2 + (a[1] & 1);
        flag[1] = (unsigned char)(a[1] >= a[0]);
    }

    for (i = 2; i < n; i += 2) {
        int prev = (i >= stride) ? dp[i - stride] : dp[i - 2];
        dp[i] = prev + a[i];
        flag[i] = 1;
    }

    for (i = 3; i < n; i += 2) {
        int keep = dp[i - 1];
        int take = dp[i - 2] + a[i] - a[i - 1];
        if (a[i] > a[i - 1] && take > keep) {
            dp[i] = take;
            flag[i] = 1;
        } else {
            dp[i] = keep;
            flag[i] = 0;
        }
    }

    for (i = stride; i < n; i += stride) {
        dp[i] += flag[i - stride] ? a[i - stride] : -a[i - stride];
    }

    for (i = 0; i < n; ++i) {
        total += dp[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parity_stride_dp(const int *a, int n, int stride, int *dp, unsigned char *flag)
{
    int i;
    int total = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    dp[0] = 1 + a[0];
    flag[0] = 1;

    if (n > 1) {
        dp[1] = 2 + (a[1] & 1);
        flag[1] = (unsigned char)(a[1] >= a[0]);
    }

    for (i = 2; i < n; i += 2) {
        int prev = (i >= stride) ? dp[i - stride] : dp[i - 2];
        dp[i] = prev + a[i];
        flag[i] = 1;
    }

    for (i = 3; i < n; i += 2) {
        int keep = dp[i - 1];
        int take = dp[i - 2] + a[i] - a[i - 1];
        if (a[i] > a[i - 1] && take > keep) {
            dp[i] = take;
            flag[i] = 1;
        } else {
            dp[i] = keep;
            flag[i] = 0;
        }
    }

    for (i = stride; i < n; i += stride) {
        int aval = a[i - stride];
        dp[i] += flag[i - stride] ? aval : -aval;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)dp + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vdp, vl);
        i += (int)vl;
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    total = __riscv_vmv_x_s_i32m1_i32(vtotal);

    return total;
}
