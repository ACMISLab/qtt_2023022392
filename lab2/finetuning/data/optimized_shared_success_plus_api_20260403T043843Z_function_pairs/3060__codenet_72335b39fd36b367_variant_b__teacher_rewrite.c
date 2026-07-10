/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3060
 * Dataset record id: teacher::codenet_72335b39fd36b367_variant_b::grounded_direct_v1
 * sample_id: codenet_72335b39fd36b367_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_block_combination_sums(
    int rows,
    int cols,
    const int matrix[rows][cols],
    int block_h,
    int block_w,
    int pick_count,
    int target_sum,
    int counts[rows][cols]
) {
    int r, c, br, bc, k, s;
    int total = 0;
    int block_area;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            counts[r][c] = 0;
        }
    }

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;
    if (block_h > rows || block_w > cols || pick_count < 0 || target_sum < 0) return 0;

    block_area = block_h * block_w;
    if (pick_count > block_area || block_area > 64) return 0;

    for (r = 0; r <= rows - block_h; ++r) {
        for (c = 0; c <= cols - block_w; ++c) {
            int values[64];
            int value_count = 0;
            int dp[pick_count + 1][target_sum + 1];

            for (k = 0; k <= pick_count; ++k) {
                for (s = 0; s <= target_sum; ++s) {
                    dp[k][s] = 0;
                }
            }
            dp[0][0] = 1;

            for (br = 0; br < block_h; ++br) {
                for (bc = 0; bc < block_w; ++bc) {
                    values[value_count++] = matrix[r + br][c + bc];
                }
            }

            for (int idx = 0; idx < value_count; ++idx) {
                int v = values[idx];
                if (v < 0 || v > target_sum) continue;
                for (k = pick_count; k >= 1; --k) {
                    for (s = target_sum; s >= v; --s) {
                        dp[k][s] += dp[k - 1][s - v];
                    }
                }
            }

            counts[r][c] = dp[pick_count][target_sum];
            total += counts[r][c];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_combination_sums(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int pick_count, int target_sum, int counts[rows][cols])
{
    int r, c, br, bc, k;
    int total = 0;
    int block_area;

    for (r = 0; r < rows; ++r) {
        int *out_row = counts[r];
        int col = 0;
        while (col < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - col));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + col), z, vl);
            col += (int)vl;
        }
    }

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;
    if (block_h > rows || block_w > cols || pick_count < 0 || target_sum < 0) return 0;

    block_area = block_h * block_w;
    if (pick_count > block_area || block_area > 64) return 0;

    for (r = 0; r <= rows - block_h; ++r) {
        for (c = 0; c <= cols - block_w; ++c) {
            int values[64];
            int value_count = 0;
            int dp[pick_count + 1][target_sum + 1];

            const int dp_cols = target_sum + 1;
            const int dp_elems = (pick_count + 1) * dp_cols;
            int *dp_flat = &dp[0][0];
            for (int i = 0; i < dp_elems; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(dp_elems - i));
                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dp_flat + i), z, vl);
                i += (int)vl;
            }
            dp[0][0] = 1;

            for (br = 0; br < block_h; ++br) {
                for (bc = 0; bc < block_w; ++bc) {
                    values[value_count++] = matrix[r + br][c + bc];
                }
            }

            for (int idx = 0; idx < value_count; ++idx) {
                int v = values[idx];
                if ((unsigned)v > (unsigned)target_sum) continue;

                for (k = pick_count; k >= 1; --k) {
                    int *cur_row = dp[k];
                    int *prev_row = dp[k - 1];
                    int sh = target_sum;
                    while (sh >= v) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(sh - v + 1));
                        int sl = sh - (int)vl + 1;

                        vint32m1_t cur = __riscv_vle32_v_i32m1((const int32_t *)(cur_row + sl), vl);
                        vint32m1_t add = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + (sl - v)), vl);
                        vint32m1_t out = __riscv_vadd_vv_i32m1(cur, add, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(cur_row + sl), out, vl);

                        sh = sl - 1;
                    }
                }
            }

            counts[r][c] = dp[pick_count][target_sum];
            total += counts[r][c];
        }
    }

    return total;
}
