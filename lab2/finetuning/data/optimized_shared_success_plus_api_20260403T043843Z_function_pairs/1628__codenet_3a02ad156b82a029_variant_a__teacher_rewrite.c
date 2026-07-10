/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1628
 * Dataset record id: teacher::codenet_3a02ad156b82a029_variant_a::grounded_direct_v1
 * sample_id: codenet_3a02ad156b82a029_variant_a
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
int count_stride_combinations(const int *values, int len, int stride, int n, int s) {
    if (values == 0 || len <= 0 || stride <= 0 || n < 0 || s < 0) {
        return 0;
    }
    if (n == 0) {
        return 1;
    }

    int width = s + 1;
    int cells = (n + 1) * width;
    int dp[cells];
    int i;

    for (i = 0; i < cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (i = 0; i < len; i += stride) {
        int v = *(values + i);
        if (v < 0 || v > s) {
            continue;
        }

        int used;
        for (used = n - 1; used >= 0; --used) {
            int src_row = used * width;
            int dst_row = (used + 1) * width;
            int sum;
            for (sum = s - v; sum >= 0; --sum) {
                int ways = dp[src_row + sum];
                if (ways == 0) {
                    continue;
                }

                int idx = dst_row + sum + v;
                int merged = dp[idx] + ways;
                if (merged < dp[idx] || merged > 2147483647) {
                    dp[idx] = 2147483647;
                } else {
                    dp[idx] = merged;
                }
            }
        }
    }

    int ans = 0;
    int base = n * width;
    for (i = 0; i <= s; ++i) {
        int merged = ans + dp[base + i];
        if (merged < ans || merged > 2147483647) {
            ans = 2147483647;
            break;
        }
        ans = merged;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_combinations(const int *values, int len, int stride, int n, int s)
{
    if (values == 0 || len <= 0 || stride <= 0 || n < 0 || s < 0) {
        return 0;
    }
    if (n == 0) {
        return 1;
    }

    int width = s + 1;
    int cells = (n + 1) * width;
    int dp[cells];

    for (int i = 0; i < cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int i = 0; i < len; i += stride) {
        int v = *(values + i);
        if (v < 0 || v > s) {
            continue;
        }

        int limit = s - v;
        for (int used = n - 1; used >= 0; --used) {
            int src_row = used * width;
            int dst_row = (used + 1) * width;

            for (int sum = 0; sum <= limit; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - sum + 1));

                vint32m1_t vways = __riscv_vle32_v_i32m1((const int32_t *)&dp[src_row + sum], vl);
                vint32m1_t vdst  = __riscv_vle32_v_i32m1((const int32_t *)&dp[dst_row + sum + v], vl);
                vint32m1_t vadd  = __riscv_vadd_vv_i32m1(vdst, vways, vl);
                vbool32_t overflow = __riscv_vmslt_vv_i32m1_b32(vadd, vdst, vl);
                vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vadd, 2147483647, overflow, vl);
                __riscv_vse32_v_i32m1((int32_t *)&dp[dst_row + sum + v], vout, vl);

                sum += (int)vl;
            }
        }
    }

    int ans = 0;
    int base = n * width;
    for (int i = 0; i <= s; ++i) {
        long long tmp = (long long)ans + (long long)dp[base + i];
        if (tmp > 2147483647LL) {
            ans = 2147483647;
            break;
        }
        ans = (int)tmp;
    }

    return ans;
}
