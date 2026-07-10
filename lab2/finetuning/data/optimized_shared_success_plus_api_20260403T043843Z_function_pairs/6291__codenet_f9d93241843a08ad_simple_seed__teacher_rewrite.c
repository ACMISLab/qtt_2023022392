/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6291
 * Dataset record id: teacher::codenet_f9d93241843a08ad_simple_seed::whitelist_strict_v1
 * sample_id: codenet_f9d93241843a08ad_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void fill_grid_paths(int a, int b, const unsigned char *bad, long long *dp) {
    for (int i = 0; i < b; ++i) {
        for (int j = 0; j < a; ++j) {
            int idx = i * a + j;
            if (bad[idx]) {
                dp[idx] = 0;
            } else if (i == 0 && j == 0) {
                dp[idx] = 1;
            } else {
                dp[idx] = (i ? dp[idx - a] : 0) + (j ? dp[idx - 1] : 0);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_grid_paths(int a, int b, const unsigned char *bad, long long *dp)
{
    if (a <= 0 || b <= 0) {
        return;
    }

    int64_t *dp64 = (int64_t *)dp;
    size_t max_len = (size_t)((a < b) ? a : b);

    int64_t prev_buf[max_len];
    int64_t curr_buf[max_len];
    int64_t prev_pad[max_len + 2];

    int64_t v0 = bad[0] ? 0 : 1;
    dp64[0] = v0;
    prev_buf[0] = v0;

    int prev_i0 = 0;
    size_t prev_len = 1;

    int smax = (a - 1) + (b - 1);
    for (int s = 1; s <= smax; ++s) {
        int i0 = s - (a - 1);
        if (i0 < 0) i0 = 0;
        int i1 = s;
        if (i1 > (b - 1)) i1 = (b - 1);

        size_t len = (size_t)(i1 - i0 + 1);

        int delta = i0 - prev_i0;
        if (delta < 0) delta = 0;

        prev_pad[0] = 0;
        for (size_t t = 0; t < prev_len; ++t) {
            prev_pad[t + 1] = prev_buf[t];
        }
        prev_pad[prev_len + 1] = 0;

        size_t k = 0;
        while (k < len) {
            size_t vl = __riscv_vsetvl_e64m1(len - k);
            const int64_t *up_ptr = prev_pad + (size_t)delta + k;
            const int64_t *left_ptr = prev_pad + (size_t)delta + 1 + k;

            vint64m1_t vup = __riscv_vle64_v_i64m1(up_ptr, vl);
            vint64m1_t vleft = __riscv_vle64_v_i64m1(left_ptr, vl);
            vint64m1_t vsum = __riscv_vadd_vv_i64m1(vup, vleft, vl);

            __riscv_vse64_v_i64m1(curr_buf + k, vsum, vl);
            k += vl;
        }

        for (size_t t = 0; t < len; ++t) {
            int i = i0 + (int)t;
            int j = s - i;
            int idx = i * a + j;

            int64_t v = curr_buf[t];
            if (bad[idx]) {
                v = 0;
                curr_buf[t] = 0;
            }
            dp64[idx] = v;
        }

        size_t tcopy = 0;
        while (tcopy < len) {
            size_t vl = __riscv_vsetvl_e64m1(len - tcopy);
            vint64m1_t v = __riscv_vle64_v_i64m1(curr_buf + tcopy, vl);
            __riscv_vse64_v_i64m1(prev_buf + tcopy, v, vl);
            tcopy += vl;
        }
        prev_len = len;
        prev_i0 = i0;
    }
}
