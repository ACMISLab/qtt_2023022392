/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4677
 * Dataset record id: teacher::codenet_b51ae7b5c4e342f2_variant_b::grounded_direct_v1
 * sample_id: codenet_b51ae7b5c4e342f2_variant_b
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
int grid_band_dp_cost(const int *grid, int rows, int cols,
                      const int *move_cost, int move_rows, int move_cols,
                      int *dp, int *next_dp) {
    int r, c, p;
    const int inf = 0x3f3f3f3f;

    if (!grid || !move_cost || !dp || !next_dp) return -1;
    if (rows <= 0 || cols <= 0 || move_rows <= 0 || move_cols < cols) return -1;

    for (c = 0; c < cols; ++c) {
        int center = grid[c];
        int left = (c > 0) ? grid[c - 1] : center;
        int right = (c + 1 < cols) ? grid[c + 1] : center;
        dp[c] = center + left + right;
    }

    for (r = 1; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            next_dp[c] = inf;
        }

        for (p = 0; p < cols; ++p) {
            int from_val = grid[(r - 1) * cols + p];
            int base = dp[p];

            if (from_val < 0) from_val = -from_val;
            from_val %= move_rows;

            for (c = 0; c < cols; ++c) {
                int center = grid[r * cols + c];
                int up = grid[(r - 1) * cols + c];
                int left = (c > 0) ? grid[r * cols + (c - 1)] : center;
                int right = (c + 1 < cols) ? grid[r * cols + (c + 1)] : center;
                int neighborhood = center + (left + right + up) / 3;
                int transition = move_cost[from_val * move_cols + c];
                int candidate = base + transition + neighborhood;

                if (candidate < next_dp[c]) {
                    next_dp[c] = candidate;
                }
            }
        }

        for (c = 0; c < cols; ++c) {
            dp[c] = next_dp[c];
        }
    }

    int best = dp[0];
    for (c = 1; c < cols; ++c) {
        if (dp[c] < best) best = dp[c];
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_band_dp_cost(const int *grid, int rows, int cols, const int *move_cost, int move_rows, int move_cols, int *dp, int *next_dp)
{
    int r, c, p;
    const int inf = 0x3f3f3f3f;

    if (!grid || !move_cost || !dp || !next_dp) return -1;
    if (rows <= 0 || cols <= 0 || move_rows <= 0 || move_cols < cols) return -1;

    for (c = 0; c < cols; ++c) {
        int center = grid[c];
        int left = (c > 0) ? grid[c - 1] : center;
        int right = (c + 1 < cols) ? grid[c + 1] : center;
        dp[c] = center + left + right;
    }

    int neighborhood_buf[cols];

    for (r = 1; r < rows; ++r) {
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next_dp + c), vinf, vl);
            c += (int)vl;
        }

        for (c = 0; c < cols; ++c) {
            int center = grid[r * cols + c];
            int up = grid[(r - 1) * cols + c];
            int left = (c > 0) ? grid[r * cols + (c - 1)] : center;
            int right = (c + 1 < cols) ? grid[r * cols + (c + 1)] : center;
            neighborhood_buf[c] = center + (left + right + up) / 3;
        }

        for (p = 0; p < cols; ++p) {
            int from_val = grid[(r - 1) * cols + p];
            int base = dp[p];

            if (from_val < 0) from_val = -from_val;
            from_val %= move_rows;

            const int *trans_row = move_cost + from_val * move_cols;

            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vtrans = __riscv_vle32_v_i32m1((const int32_t *)(trans_row + c), vl);
                vint32m1_t vneigh = __riscv_vle32_v_i32m1((const int32_t *)(neighborhood_buf + c), vl);
                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vtrans, vneigh, vl);
                vcand = __riscv_vadd_vx_i32m1(vcand, (int32_t)base, vl);
                vint32m1_t vbest = __riscv_vle32_v_i32m1((const int32_t *)(next_dp + c), vl);
                vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next_dp + c), vbest, vl);

                c += (int)vl;
            }
        }

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)(next_dp + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp + c), vdp, vl);
            c += (int)vl;
        }
    }

    int best = dp[0];
    for (c = 1; c < cols; ++c) {
        if (dp[c] < best) best = dp[c];
    }

    return best;
}
