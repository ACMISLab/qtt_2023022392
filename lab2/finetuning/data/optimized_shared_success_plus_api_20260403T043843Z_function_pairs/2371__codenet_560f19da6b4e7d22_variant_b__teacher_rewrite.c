/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2371
 * Dataset record id: teacher::codenet_560f19da6b4e7d22_variant_b::grounded_direct_v1
 * sample_id: codenet_560f19da6b4e7d22_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int smooth_min_path_score(int m, int n, const int src[m][n], int dp[m][n])
{
    if (m <= 0 || n <= 0) {
        return 0;
    }

    dp[0][0] = src[0][0];

    for (int col = 1; col < n; ++col) {
        dp[0][col] = dp[0][col - 1] + src[0][col];
    }

    for (int row = 1; row < m; ++row) {
        dp[row][0] = dp[row - 1][0] + src[row][0];
    }

    for (int row = 1; row < m; ++row) {
        for (int col = 1; col < n; ++col) {
            int best = dp[row - 1][col];
            if (dp[row][col - 1] < best) {
                best = dp[row][col - 1];
            }
            if (dp[row - 1][col - 1] < best) {
                best = dp[row - 1][col - 1];
            }

            int neighbor_bias = src[row - 1][col] + src[row][col - 1];
            dp[row][col] = best + src[row][col] + neighbor_bias / 4;
        }
    }

    return dp[m - 1][n - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_min_path_score(int m, int n, const int src[m][n], int dp[m][n])
{
    if (m <= 0 || n <= 0) {
        return 0;
    }

    dp[0][0] = src[0][0];

    for (int col = 1; col < n; ++col) {
        dp[0][col] = dp[0][col - 1] + src[0][col];
    }

    for (int row = 1; row < m; ++row) {
        dp[row][0] = dp[row - 1][0] + src[row][0];
    }

    if (m <= 1 || n <= 1) {
        return dp[m - 1][n - 1];
    }

    const ptrdiff_t diag_stride_bytes = (ptrdiff_t)(n - 1) * (ptrdiff_t)sizeof(int32_t);
    const ptrdiff_t diag_stride_elems = (ptrdiff_t)(n - 1);

    for (int d = 2; d <= (m - 1) + (n - 1); ++d) {
        int r_start = d - (n - 1);
        if (r_start < 1) r_start = 1;
        int r_end = d - 1;
        if (r_end > m - 1) r_end = m - 1;
        if (r_start > r_end) continue;

        int len = r_end - r_start + 1;
        int c_start = d - r_start;

        int32_t *dp_base = (int32_t *)&dp[r_start][c_start];
        const int32_t *dp_up = dp_base - n;
        const int32_t *dp_left = dp_base - 1;
        const int32_t *dp_diag = dp_base - (n + 1);

        const int32_t *src_base = (const int32_t *)&src[r_start][c_start];
        const int32_t *src_up = src_base - n;
        const int32_t *src_left = src_base - 1;

        while (len > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)len);

            vint32m1_t v_up = __riscv_vlse32_v_i32m1(dp_up, diag_stride_bytes, vl);
            vint32m1_t v_left = __riscv_vlse32_v_i32m1(dp_left, diag_stride_bytes, vl);
            vint32m1_t v_diag = __riscv_vlse32_v_i32m1(dp_diag, diag_stride_bytes, vl);

            vint32m1_t best = __riscv_vmin_vv_i32m1(v_up, v_left, vl);
            best = __riscv_vmin_vv_i32m1(best, v_diag, vl);

            vint32m1_t v_src = __riscv_vlse32_v_i32m1(src_base, diag_stride_bytes, vl);
            vint32m1_t v_up_src = __riscv_vlse32_v_i32m1(src_up, diag_stride_bytes, vl);
            vint32m1_t v_left_src = __riscv_vlse32_v_i32m1(src_left, diag_stride_bytes, vl);
            vint32m1_t neighbor_bias = __riscv_vadd_vv_i32m1(v_up_src, v_left_src, vl);

            vint32m1_t bias_term = __riscv_vdiv_vx_i32m1(neighbor_bias, 4, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(best, v_src, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bias_term, vl);

            __riscv_vsse32_v_i32m1(dp_base, diag_stride_bytes, sum, vl);

            ptrdiff_t step = (ptrdiff_t)vl * diag_stride_elems;
            dp_base += step;
            dp_up += step;
            dp_left += step;
            dp_diag += step;
            src_base += step;
            src_up += step;
            src_left += step;
            len -= (int)vl;
        }
    }

    return dp[m - 1][n - 1];
}
