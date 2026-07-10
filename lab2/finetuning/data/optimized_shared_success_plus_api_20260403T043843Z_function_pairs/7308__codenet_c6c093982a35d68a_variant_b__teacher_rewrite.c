/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7308
 * Dataset record id: teacher::codenet_c6c093982a35d68a_variant_b::grounded_direct_v1
 * sample_id: codenet_c6c093982a35d68a_variant_b
 * split: test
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
long long digit_sum_layer_dp(int depth, int sum_cap, long long *dp, int stride) {
    if (depth < 0 || sum_cap < 0 || stride < sum_cap + 1 || dp == 0) {
        return 0;
    }

    for (int r = 0; r <= depth; ++r) {
        for (int c = 0; c <= sum_cap; ++c) {
            dp[r * stride + c] = 0;
        }
    }

    dp[0] = 1;

    for (int d = 0; d < depth; ++d) {
        long long *cur = dp + d * stride;
        long long *next = dp + (d + 1) * stride;

        for (int s = 0; s <= sum_cap; ++s) {
            long long ways = cur[s];
            if (ways == 0) {
                continue;
            }

            int max_digit = sum_cap - s;
            if (max_digit > 9) {
                max_digit = 9;
            }

            for (int digit = 0; digit <= max_digit; ++digit) {
                next[s + digit] += ways;
            }
        }
    }

    long long total = 0;
    long long *last = dp + depth * stride;
    for (int s = 0; s <= sum_cap; ++s) {
        total += last[s];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long digit_sum_layer_dp(int depth, int sum_cap, long long *dp, int stride)
{
    if (depth < 0 || sum_cap < 0 || stride < sum_cap + 1 || dp == 0) {
        return 0;
    }

    int width = sum_cap + 1;
    for (int r = 0; r <= depth; ++r) {
        long long *row = dp + r * stride;
        int c = 0;
        while (c < width) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(width - c));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(row + c), vz, vl);
            c += (int)vl;
        }
    }

    dp[0] = 1;

    int max_digit = sum_cap < 9 ? sum_cap : 9;
    for (int d = 0; d < depth; ++d) {
        long long *cur = dp + d * stride;
        long long *next = dp + (d + 1) * stride;

        for (int digit = 0; digit <= max_digit; ++digit) {
            int len = sum_cap - digit + 1;
            int s = 0;
            while (s < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - s));
                vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)(cur + s), vl);
                vint64m1_t vnext = __riscv_vle64_v_i64m1((const int64_t *)(next + digit + s), vl);
                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vnext, vcur, vl);
                __riscv_vse64_v_i64m1((int64_t *)(next + digit + s), vsum, vl);
                s += (int)vl;
            }
        }
    }

    long long *last = dp + depth * stride;
    int n = sum_cap + 1;

    size_t vl = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);

    int s = 0;
    for (; s + (int)vl <= n; s += (int)vl) {
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(last + s), vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
    }
    long long tail_sum = 0;
    for (; s < n; ++s) {
        tail_sum += last[s];
    }

    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vl), vl);
    long long total = 0;
    __riscv_vse64_v_i64m1((int64_t *)&total, vsum, __riscv_vsetvl_e64m1(1));
    return total + tail_sum;
}
