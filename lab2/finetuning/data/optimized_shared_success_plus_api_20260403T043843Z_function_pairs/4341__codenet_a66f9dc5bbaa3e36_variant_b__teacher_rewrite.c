/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4341
 * Dataset record id: teacher::codenet_a66f9dc5bbaa3e36_variant_b::grounded_direct_v1
 * sample_id: codenet_a66f9dc5bbaa3e36_variant_b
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
int maximize_k_nonoverlap_windows(const int *matrix, int rows, int cols, int win_h, int win_w, int k) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || k <= 0) {
        return 0;
    }
    if (win_h > rows || win_w > cols) {
        return 0;
    }

    int ncols = cols - win_w + 1;
    int max_pick = (ncols + win_w - 1) / win_w;
    if (k > max_pick) {
        return 0;
    }

    const int neg_inf = -1000000000;
    int best_total = neg_inf;

    for (int top = 0; top <= rows - win_h; ++top) {
        int col_acc[cols];
        for (int c = 0; c < cols; ++c) {
            int s = 0;
            for (int r = 0; r < win_h; ++r) {
                s += matrix[(top + r) * cols + c];
            }
            col_acc[c] = s;
        }

        int window_sum[ncols];
        int running = 0;
        for (int c = 0; c < win_w; ++c) {
            running += col_acc[c];
        }
        window_sum[0] = running;
        for (int left = 1; left < ncols; ++left) {
            running += col_acc[left + win_w - 1];
            running -= col_acc[left - 1];
            window_sum[left] = running;
        }

        int span = ncols + win_w + 1;
        int dp[k + 1][span];
        for (int pick = 0; pick <= k; ++pick) {
            for (int c = 0; c < span; ++c) {
                dp[pick][c] = (pick == 0) ? 0 : neg_inf;
            }
        }

        for (int pick = 1; pick <= k; ++pick) {
            for (int c = ncols - 1; c >= 0; --c) {
                int skip = dp[pick][c + 1];
                int take = neg_inf;
                if (dp[pick - 1][c + win_w] != neg_inf) {
                    take = window_sum[c] + dp[pick - 1][c + win_w];
                }
                dp[pick][c] = (take > skip) ? take : skip;
            }
        }

        if (dp[k][0] > best_total) {
            best_total = dp[k][0];
        }
    }

    return (best_total == neg_inf) ? 0 : best_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximize_k_nonoverlap_windows(const int *matrix, int rows, int cols, int win_h, int win_w, int k)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || k <= 0) {
        return 0;
    }
    if (win_h > rows || win_w > cols) {
        return 0;
    }

    int ncols = cols - win_w + 1;
    int max_pick = (ncols + win_w - 1) / win_w;
    if (k > max_pick) {
        return 0;
    }

    const int neg_inf = -1000000000;
    int best_total = neg_inf;

    for (int top = 0; top <= rows - win_h; ++top) {
        int col_acc[cols];

        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(col_acc + c0), vz, vl);
            c0 += (int)vl;
        }

        for (int r = 0; r < win_h; ++r) {
            const int *row_ptr = matrix + (top + r) * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(col_acc + c), vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                __riscv_vse32_v_i32m1((int32_t *)(col_acc + c), vacc, vl);
                c += (int)vl;
            }
        }

        int window_sum[ncols];
        int running = 0;
        for (int c = 0; c < win_w; ++c) {
            running += col_acc[c];
        }
        window_sum[0] = running;
        for (int left = 1; left < ncols; ++left) {
            running += col_acc[left + win_w - 1];
            running -= col_acc[left - 1];
            window_sum[left] = running;
        }

        int span = ncols + win_w + 1;
        int dp[k + 1][span];
        {
            int c = 0;
            while (c < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dp[0] + c), vz, vl);
                c += (int)vl;
            }
        }
        for (int pick = 1; pick <= k; ++pick) {
            int c = 0;
            while (c < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - c));
                vint32m1_t vni = __riscv_vmv_v_x_i32m1(neg_inf, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dp[pick] + c), vni, vl);
                c += (int)vl;
            }
        }

        for (int pick = 1; pick <= k; ++pick) {
            for (int c = ncols - 1; c >= 0; --c) {
                int skip = dp[pick][c + 1];
                int take = neg_inf;
                if (dp[pick - 1][c + win_w] != neg_inf) {
                    take = window_sum[c] + dp[pick - 1][c + win_w];
                }
                dp[pick][c] = (take > skip) ? take : skip;
            }
        }

        if (dp[k][0] > best_total) {
            best_total = dp[k][0];
        }
    }

    return (best_total == neg_inf) ? 0 : best_total;
}
