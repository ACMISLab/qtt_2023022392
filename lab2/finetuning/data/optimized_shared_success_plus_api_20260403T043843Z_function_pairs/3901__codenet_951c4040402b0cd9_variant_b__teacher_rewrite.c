/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3901
 * Dataset record id: teacher::codenet_951c4040402b0cd9_variant_b::grounded_direct_v1
 * sample_id: codenet_951c4040402b0cd9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int compute_ragged_path_score(
    const int *grid,
    const int *row_offset,
    const int *row_len,
    int rows,
    int *prev_dp,
    int *curr_dp
) {
    const int NEG_INF = -1073741824;

    if (!grid || !row_offset || !row_len || !prev_dp || !curr_dp || rows <= 0) {
        return 0;
    }

    int first_cols = row_len[0];
    if (first_cols <= 0) {
        return 0;
    }

    int first_base = row_offset[0];
    for (int j = 0; j < first_cols; ++j) {
        prev_dp[j] = grid[first_base + j];
    }

    for (int i = 1; i < rows; ++i) {
        int prev_cols = row_len[i - 1];
        int curr_cols = row_len[i];
        int curr_base = row_offset[i];

        for (int j = 0; j < curr_cols; ++j) {
            curr_dp[j] = NEG_INF;
        }

        for (int j = 0; j < curr_cols; ++j) {
            int best = NEG_INF;

            int p0 = j - 1;
            int p1 = j;
            int p2 = j + 1;

            if (p0 >= 0 && p0 < prev_cols && prev_dp[p0] > best) best = prev_dp[p0];
            if (p1 >= 0 && p1 < prev_cols && prev_dp[p1] > best) best = prev_dp[p1];
            if (p2 >= 0 && p2 < prev_cols && prev_dp[p2] > best) best = prev_dp[p2];

            if (best == NEG_INF) {
                continue;
            }

            int neighborhood_sum = 0;
            int left = (j > 0) ? (j - 1) : j;
            int right = (j + 1 < curr_cols) ? (j + 1) : j;
            for (int k = left; k <= right; ++k) {
                neighborhood_sum += grid[curr_base + k];
            }

            int self = grid[curr_base + j];
            curr_dp[j] = best + self + (neighborhood_sum - self) / 4;
        }

        for (int j = 0; j < curr_cols; ++j) {
            prev_dp[j] = curr_dp[j];
        }
    }

    int last_cols = row_len[rows - 1];
    if (last_cols <= 0) {
        return 0;
    }

    int answer = NEG_INF;
    for (int j = 0; j < last_cols; ++j) {
        if (prev_dp[j] > answer) {
            answer = prev_dp[j];
        }
    }

    return (answer == NEG_INF) ? 0 : answer;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_ragged_path_score(const int *grid, const int *row_offset, const int *row_len, int rows, int *prev_dp, int *curr_dp)
{
    const int NEG_INF = -1073741824;

    if (!grid || !row_offset || !row_len || !prev_dp || !curr_dp || rows <= 0) {
        return 0;
    }

    int first_cols = row_len[0];
    if (first_cols <= 0) {
        return 0;
    }

    int first_base = row_offset[0];
    for (int j = 0; j < first_cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(first_cols - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(grid + first_base + j), vl);
        __riscv_vse32_v_i32m1((int32_t *)(prev_dp + j), v, vl);
        j += (int)vl;
    }

    for (int i = 1; i < rows; ++i) {
        int prev_cols = row_len[i - 1];
        int curr_cols = row_len[i];
        int curr_base = row_offset[i];

        for (int j = 0; j < curr_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(curr_cols - j));
            vint32m1_t vneg = __riscv_vmv_v_x_i32m1(NEG_INF, vl);
            __riscv_vse32_v_i32m1((int32_t *)(curr_dp + j), vneg, vl);
            j += (int)vl;
        }

        int interior_end = curr_cols - 1;
        int prev_limit = prev_cols - 1;
        if (interior_end > prev_limit) interior_end = prev_limit;

        if (interior_end > 1) {
            {
                int j = 0;
                int best = NEG_INF;
                int p0 = j - 1, p1 = j, p2 = j + 1;
                if (p0 >= 0 && p0 < prev_cols && prev_dp[p0] > best) best = prev_dp[p0];
                if (p1 >= 0 && p1 < prev_cols && prev_dp[p1] > best) best = prev_dp[p1];
                if (p2 >= 0 && p2 < prev_cols && prev_dp[p2] > best) best = prev_dp[p2];
                if (best != NEG_INF) {
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < curr_cols) ? (j + 1) : j;
                    int neighborhood_sum = 0;
                    for (int k = left; k <= right; ++k) {
                        neighborhood_sum += grid[curr_base + k];
                    }
                    int self = grid[curr_base + j];
                    curr_dp[j] = best + self + (neighborhood_sum - self) / 4;
                }
            }

            for (int j = 1; j < interior_end; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));
                vint32m1_t vp0 = __riscv_vle32_v_i32m1((const int32_t *)(prev_dp + j - 1), vl);
                vint32m1_t vp1 = __riscv_vle32_v_i32m1((const int32_t *)(prev_dp + j), vl);
                vint32m1_t vp2 = __riscv_vle32_v_i32m1((const int32_t *)(prev_dp + j + 1), vl);

                vint32m1_t vbest = __riscv_vmax_vv_i32m1(vp0, vp1, vl);
                vbest = __riscv_vmax_vv_i32m1(vbest, vp2, vl);

                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(grid + curr_base + j - 1), vl);
                vint32m1_t vself = __riscv_vle32_v_i32m1((const int32_t *)(grid + curr_base + j), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(grid + curr_base + j + 1), vl);
                vint32m1_t vlr = __riscv_vadd_vv_i32m1(vleft, vright, vl);

                vint32m1_t vsign = __riscv_vsra_vx_i32m1(vlr, 31, vl);
                vint32m1_t vbias = __riscv_vand_vx_i32m1(vsign, 3, vl);
                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vlr, vbias, vl);
                vint32m1_t vdiv4 = __riscv_vsra_vx_i32m1(vtmp, 2, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vbest, vself, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdiv4, vl);

                vbool32_t mvalid = __riscv_vmsne_vx_i32m1_b32(vbest, NEG_INF, vl);
                __riscv_vse32_v_i32m1_m(mvalid, (int32_t *)(curr_dp + j), vsum, vl);

                j += (int)vl;
            }

            for (int j = interior_end; j < curr_cols; ++j) {
                int best = NEG_INF;
                int p0 = j - 1, p1 = j, p2 = j + 1;
                if (p0 >= 0 && p0 < prev_cols && prev_dp[p0] > best) best = prev_dp[p0];
                if (p1 >= 0 && p1 < prev_cols && prev_dp[p1] > best) best = prev_dp[p1];
                if (p2 >= 0 && p2 < prev_cols && prev_dp[p2] > best) best = prev_dp[p2];
                if (best == NEG_INF) {
                    continue;
                }

                int left = (j > 0) ? (j - 1) : j;
                int right = (j + 1 < curr_cols) ? (j + 1) : j;
                int neighborhood_sum = 0;
                for (int k = left; k <= right; ++k) {
                    neighborhood_sum += grid[curr_base + k];
                }
                int self = grid[curr_base + j];
                curr_dp[j] = best + self + (neighborhood_sum - self) / 4;
            }
        } else {
            for (int j = 0; j < curr_cols; ++j) {
                int best = NEG_INF;
                int p0 = j - 1, p1 = j, p2 = j + 1;
                if (p0 >= 0 && p0 < prev_cols && prev_dp[p0] > best) best = prev_dp[p0];
                if (p1 >= 0 && p1 < prev_cols && prev_dp[p1] > best) best = prev_dp[p1];
                if (p2 >= 0 && p2 < prev_cols && prev_dp[p2] > best) best = prev_dp[p2];
                if (best == NEG_INF) {
                    continue;
                }

                int left = (j > 0) ? (j - 1) : j;
                int right = (j + 1 < curr_cols) ? (j + 1) : j;
                int neighborhood_sum = 0;
                for (int k = left; k <= right; ++k) {
                    neighborhood_sum += grid[curr_base + k];
                }
                int self = grid[curr_base + j];
                curr_dp[j] = best + self + (neighborhood_sum - self) / 4;
            }
        }

        for (int j = 0; j < curr_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(curr_cols - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(curr_dp + j), vl);
            __riscv_vse32_v_i32m1((int32_t *)(prev_dp + j), v, vl);
            j += (int)vl;
        }
    }

    int last_cols = row_len[rows - 1];
    if (last_cols <= 0) {
        return 0;
    }

    int answer = NEG_INF;
    for (int j = 0; j < last_cols; ++j) {
        if (prev_dp[j] > answer) {
            answer = prev_dp[j];
        }
    }

    return (answer == NEG_INF) ? 0 : answer;
}
