/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0599
 * Dataset record id: teacher::codenet_21d26ff7121170e4_variant_a::profile_specialized_v1
 * sample_id: codenet_21d26ff7121170e4_variant_a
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
int count_stride_limited_sums(const int *values, int n, int target, int stride, int *dp, int dp_len) {
    if (!values || !dp || n <= 0 || target < 0 || stride <= 0 || dp_len <= target) return 0;

    int i = 0;
    while (i <= target) {
        dp[i] = 0;
        i++;
    }
    dp[0] = 1;

    i = 0;
    while (i < n) {
        int raw = values[i * stride];
        int unit = raw < 0 ? -raw : raw;
        unit = (unit % 9) + 1;

        int s = target;
        while (s >= 0) {
            int add = 0;
            int p = 0;
            while (p < 10) {
                int prev = s - unit * (p + 1);
                if (prev < 0) break;
                if (raw >= 0 || (p & 1) == 0) {
                    add += dp[prev];
                }
                p++;
            }

            if (add > 0) {
                long long merged = (long long)dp[s] + (long long)add;
                dp[s] = merged > 2147483647LL ? 2147483647 : (int)merged;
            }
            s--;
        }
        i++;
    }

    return dp[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_limited_sums(const int *values, int n, int target, int stride, int *dp, int dp_len)
{
    if (!values || !dp || n <= 0 || target < 0 || stride <= 0 || dp_len <= target) return 0;

    int init_count = target + 1;
    int z = 0;
    while (z < init_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(init_count - z));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + z, vzero, vl);
        z += (int)vl;
    }
    dp[0] = 1;

    const int *ptr = values;
    for (int i = 0; i < n; ++i, ptr += stride) {
        int raw = *ptr;
        int unit = raw < 0 ? -raw : raw;
        unit = (unit % 9) + 1;

        for (int s = target; s >= 0; --s) {
            int add = 0;
            for (int p = 0; p < 10; ++p) {
                int prev = s - unit * (p + 1);
                if (prev < 0) {
                    break;
                }
                if (raw >= 0 || (p & 1) == 0) {
                    add += dp[prev];
                }
            }

            if (add > 0) {
                long long merged = (long long)dp[s] + (long long)add;
                dp[s] = merged > 2147483647LL ? 2147483647 : (int)merged;
            }
        }
    }

    return dp[target];
}
