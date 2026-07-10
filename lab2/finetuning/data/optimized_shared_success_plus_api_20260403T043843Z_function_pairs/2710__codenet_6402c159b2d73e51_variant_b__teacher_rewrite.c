/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2710
 * Dataset record id: teacher::codenet_6402c159b2d73e51_variant_b::grounded_direct_v1
 * sample_id: codenet_6402c159b2d73e51_variant_b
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
int count_digit_subset_in_blocks(const int *grid, int rows, int cols, int stride,
                                 int block_rows, int block_cols,
                                 int pick_count, int target_sum) {
    if (grid == 0 || rows <= 0 || cols <= 0 || stride < cols ||
        block_rows <= 0 || block_cols <= 0 ||
        block_rows > rows || block_cols > cols ||
        pick_count < 0 || pick_count > 10 ||
        target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int total = 0;

    for (int r0 = 0; r0 <= rows - block_rows; ++r0) {
        for (int c0 = 0; c0 <= cols - block_cols; ++c0) {
            int used_digit[10];
            for (int i = 0; i < 10; ++i) {
                used_digit[i] = 0;
            }

            for (int br = 0; br < block_rows; ++br) {
                const int *row_ptr = grid + (r0 + br) * stride + c0;
                for (int bc = 0; bc < block_cols; ++bc) {
                    int v = row_ptr[bc];
                    if (v >= 0 && v <= 9) {
                        used_digit[v] = 1;
                    }
                }
            }

            int dp[11][46];
            for (int k = 0; k <= 10; ++k) {
                for (int s = 0; s <= 45; ++s) {
                    dp[k][s] = 0;
                }
            }
            dp[0][0] = 1;

            for (int d = 0; d <= 9; ++d) {
                if (!used_digit[d]) {
                    continue;
                }
                for (int k = pick_count; k >= 1; --k) {
                    for (int s = 45; s >= d; --s) {
                        dp[k][s] += dp[k - 1][s - d];
                    }
                }
            }

            total += dp[pick_count][target_sum];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_subset_in_blocks(const int *grid, int rows, int cols, int stride, int block_rows, int block_cols, int pick_count, int target_sum)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || stride < cols ||
        block_rows <= 0 || block_cols <= 0 ||
        block_rows > rows || block_cols > cols ||
        pick_count < 0 || pick_count > 10 ||
        target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int total = 0;

    for (int r0 = 0; r0 <= rows - block_rows; ++r0) {
        for (int c0 = 0; c0 <= cols - block_cols; ++c0) {
            int used_digit[10];
            for (int i = 0; i < 10; ++i) {
                used_digit[i] = 0;
            }

            for (int br = 0; br < block_rows; ++br) {
                const int *row_ptr = grid + (r0 + br) * stride + c0;
                for (int bc = 0; bc < block_cols; ++bc) {
                    int v = row_ptr[bc];
                    if ((unsigned int)v <= 9u) {
                        used_digit[v] = 1;
                    }
                }
            }

            int dp[11][46];
            int *dp_flat = &dp[0][0];
            size_t dp_elems = (size_t)(11 * 46);
            size_t dp_i = 0;
            while (dp_i < dp_elems) {
                size_t vl = __riscv_vsetvl_e32m1(dp_elems - dp_i);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(dp_flat + dp_i, vzero, vl);
                dp_i += vl;
            }
            dp[0][0] = 1;

            for (int d = 0; d <= 9; ++d) {
                if (!used_digit[d]) {
                    continue;
                }
                for (int k = pick_count; k >= 1; --k) {
                    int *dp_k = dp[k];
                    int *dp_prev = dp[k - 1];
                    for (int s = 45; s >= d; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(s - d + 1));
                        int start_s = s - (int)vl + 1;
                        vint32m1_t vcur = __riscv_vle32_v_i32m1(dp_k + start_s, vl);
                        vint32m1_t vadd = __riscv_vle32_v_i32m1(dp_prev + (start_s - d), vl);
                        vcur = __riscv_vadd_vv_i32m1(vcur, vadd, vl);
                        __riscv_vse32_v_i32m1(dp_k + start_s, vcur, vl);
                        s = start_s - 1;
                    }
                }
            }

            total += dp[pick_count][target_sum];
        }
    }

    return total;
}
