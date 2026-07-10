/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1078
 * Dataset record id: teacher::codenet_2602cf91dc144ca7_variant_a::grounded_direct_v1
 * sample_id: codenet_2602cf91dc144ca7_variant_a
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
int count_increasing_k_sum(const int *values, int length, int pick, int target, int *dp, int dp_len) {
    if (!values || !dp || length <= 0 || pick < 0 || target < 0) {
        return 0;
    }

    int stride = target + 1;
    long long cells = (long long)(pick + 1) * (long long)stride;
    if (cells <= 0 || dp_len < cells) {
        return 0;
    }

    for (long long i = 0; i < cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int idx = 0; idx < length; ++idx) {
        int v = values[idx];
        if (v <= 0 || v > target) {
            continue;
        }

        int max_used = idx + 1;
        if (max_used > pick) {
            max_used = pick;
        }

        for (int used = max_used; used >= 1; --used) {
            int *curr = dp + used * stride;
            int *prev = curr - stride;

            for (int s = target; s >= v; --s) {
                int ways = prev[s - v];
                if (ways != 0) {
                    curr[s] += ways;
                }
            }
        }
    }

    return dp[pick * stride + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_k_sum(const int *values, int length, int pick, int target, int *dp, int dp_len)
{
    if (!values || !dp || length <= 0 || pick < 0 || target < 0) {
        return 0;
    }

    int stride = target + 1;
    long long cells = (long long)(pick + 1) * (long long)stride;
    if (cells <= 0 || (long long)dp_len < cells) {
        return 0;
    }

    for (long long i = 0; i < cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + i, vz, vl);
        i += (long long)vl;
    }
    dp[0] = 1;

    for (int idx = 0; idx < length; ++idx) {
        int v = values[idx];
        if (v <= 0 || v > target) {
            continue;
        }

        int max_used = idx + 1;
        if (max_used > pick) {
            max_used = pick;
        }

        for (int used = max_used; used >= 1; --used) {
            int *curr = dp + used * stride;
            int *prev = curr - stride;

            for (int s = target; s >= v; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(s - v + 1));
                int start = s - (int)vl + 1;

                vint32m1_t vc = __riscv_vle32_v_i32m1(curr + start, vl);
                vint32m1_t vp = __riscv_vle32_v_i32m1(prev + start - v, vl);
                vint32m1_t vo = __riscv_vadd_vv_i32m1(vc, vp, vl);
                __riscv_vse32_v_i32m1(curr + start, vo, vl);

                s = start - 1;
            }
        }
    }

    return dp[pick * stride + target];
}
