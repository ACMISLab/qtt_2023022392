/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4642
 * Dataset record id: teacher::codenet_b38136c23f03d733_variant_b::grounded_direct_v1
 * sample_id: codenet_b38136c23f03d733_variant_b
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
int has_feasible_dual_neighborhood_order(const int *grid, int rows, int cols, int radius) {
    if (!grid || rows <= 0 || cols < 2 || radius < 0) {
        return 0;
    }
    if (radius > rows / 2 || radius > (cols - 2) / 2) {
        return 0;
    }

    int active_rows = rows - 2 * radius;
    if (active_rows <= 0 || active_rows > 20) {
        return 0;
    }

    int left_col = radius;
    int right_col = cols - radius - 1;
    unsigned int trials = 1u << active_rows;

    for (unsigned int mask = 0; mask < trials; ++mask) {
        int last_left = -2147483647 - 1;
        int last_right = -2147483647 - 1;
        int r_idx;

        for (r_idx = 0; r_idx < active_rows; ++r_idx) {
            int r = r_idx + radius;
            int left_sum = 0;
            int right_sum = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                const int *row_ptr = grid + (r + dr) * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    left_sum += row_ptr[left_col + dc];
                    right_sum += row_ptr[right_col + dc];
                }
            }

            if ((mask >> r_idx) & 1u) {
                if (left_sum < last_left) {
                    break;
                }
                last_left = left_sum;
            } else {
                if (right_sum < last_right) {
                    break;
                }
                last_right = right_sum;
            }
        }

        if (r_idx == active_rows) {
            return 1;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_feasible_dual_neighborhood_order(const int *grid, int rows, int cols, int radius)
{
    if (!grid || rows <= 0 || cols < 2 || radius < 0) {
        return 0;
    }
    if (radius > rows / 2 || radius > (cols - 2) / 2) {
        return 0;
    }

    int active_rows = rows - 2 * radius;
    if (active_rows <= 0 || active_rows > 20) {
        return 0;
    }

    int left_col = radius;
    int right_col = cols - radius - 1;
    int window = 2 * radius + 1;

    int left_sums[20];
    int right_sums[20];

    size_t vl = __riscv_vsetvl_e32m1((size_t)window);
    int vl_i = (int)vl;
    int full = (window / vl_i) * vl_i;

    for (int r_idx = 0; r_idx < active_rows; ++r_idx) {
        int r = r_idx + radius;

        vint32m1_t vsum_left = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum_right = __riscv_vmv_v_x_i32m1(0, vl);

        int tail_left = 0;
        int tail_right = 0;

        for (int dr = -radius; dr <= radius; ++dr) {
            const int *row_ptr = grid + (r + dr) * cols;
            const int *left_ptr = row_ptr + (left_col - radius);
            const int *right_ptr = row_ptr + (right_col - radius);

            for (int off = 0; off < full; off += vl_i) {
                vint32m1_t vleft = __riscv_vle32_v_i32m1(left_ptr + off, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(right_ptr + off, vl);
                vsum_left = __riscv_vadd_vv_i32m1(vsum_left, vleft, vl);
                vsum_right = __riscv_vadd_vv_i32m1(vsum_right, vright, vl);
            }

            for (int dc = full; dc < window; ++dc) {
                tail_left += left_ptr[dc];
                tail_right += right_ptr[dc];
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red_l = __riscv_vredsum_vs_i32m1_i32m1(vsum_left, vzero, vl);
        vint32m1_t red_r = __riscv_vredsum_vs_i32m1_i32m1(vsum_right, vzero, vl);

        int sum_l = 0;
        int sum_r = 0;
        __riscv_vse32_v_i32m1(&sum_l, red_l, 1);
        __riscv_vse32_v_i32m1(&sum_r, red_r, 1);

        left_sums[r_idx] = sum_l + tail_left;
        right_sums[r_idx] = sum_r + tail_right;
    }

    const int NONE = active_rows;
    unsigned char dp[21][21] = {0};
    dp[NONE][NONE] = 1;

    for (int idx = 0; idx < active_rows; ++idx) {
        unsigned char next[21][21] = {0};
        for (int l = 0; l <= active_rows; ++l) {
            for (int rr = 0; rr <= active_rows; ++rr) {
                if (!dp[l][rr]) {
                    continue;
                }

                if (l == NONE || left_sums[idx] >= left_sums[l]) {
                    next[idx][rr] = 1;
                }
                if (rr == NONE || right_sums[idx] >= right_sums[rr]) {
                    next[l][idx] = 1;
                }
            }
        }
        for (int l = 0; l <= active_rows; ++l) {
            for (int rr = 0; rr <= active_rows; ++rr) {
                dp[l][rr] = next[l][rr];
            }
        }
    }

    for (int l = 0; l <= active_rows; ++l) {
        for (int rr = 0; rr <= active_rows; ++rr) {
            if (dp[l][rr]) {
                return 1;
            }
        }
    }

    return 0;
}
