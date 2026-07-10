/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6567
 * Dataset record id: teacher::codenet_135fcfcf7ef6bb08_variant_b::typed_lane_retry_v1
 * sample_id: codenet_135fcfcf7ef6bb08_variant_b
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
int greedy_neighborhood_block_sum(const int *matrix, int rows, int cols,
                                  int start_row, int start_col,
                                  int steps, int budget, int flag[10]) {
    int dr[10] = {0, 0, 1, 0, -1, 1, 1, -1, -1, 2};
    int dc[10] = {0, 1, 0, -1, 0, 1, -1, 1, -1, 0};
    int total = 0;
    int r = start_row;
    int c = start_col;

    if (!matrix || !flag || rows <= 0 || cols <= 0 || steps <= 0) {
        return 0;
    }

    if (r < 0) r = 0;
    if (r >= rows) r = rows - 1;
    if (c < 0) c = 0;
    if (c >= cols) c = cols - 1;

    for (int step = 0; step < steps; ++step) {
        int best_k = -1;
        int best_gain = -2147483647;

        for (int k = 0; k < 10; ++k) {
            int nr, nc, gain;

            if (flag[k] == 1 || budget - k < 0) {
                continue;
            }

            nr = r + dr[k];
            nc = c + dc[k];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }

            gain = 0;
            for (int rr = nr - 1; rr <= nr + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = nc - 1; cc <= nc + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    gain += matrix[rr * cols + cc];
                }
            }

            if (gain > best_gain) {
                best_gain = gain;
                best_k = k;
            }
        }

        if (best_k < 0) {
            break;
        }

        flag[best_k] = 1;
        budget -= best_k;
        r += dr[best_k];
        c += dc[best_k];
        total += best_gain;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int greedy_neighborhood_block_sum(const int *matrix, int rows, int cols, int start_row, int start_col, int steps, int budget, int flag[10])
{
    int dr[10] = {0, 0, 1, 0, -1, 1, 1, -1, -1, 2};
    int dc[10] = {0, 1, 0, -1, 0, 1, -1, 1, -1, 0};
    int total = 0;
    int r = start_row;
    int c = start_col;

    if (!matrix || !flag || rows <= 0 || cols <= 0 || steps <= 0) {
        return 0;
    }

    if (r < 0) r = 0;
    if (r >= rows) r = rows - 1;
    if (c < 0) c = 0;
    if (c >= cols) c = cols - 1;

    for (int step = 0; step < steps; ++step) {
        int best_k = -1;
        int best_gain = -2147483647;

        for (int k = 0; k < 10; ++k) {
            int nr, nc, gain;

            if (flag[k] == 1 || budget - k < 0) {
                continue;
            }

            nr = r + dr[k];
            nc = c + dc[k];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }

            gain = 0;
            int cc_start = nc - 1;
            int cc_end = nc + 1;
            if (cc_start < 0) cc_start = 0;
            if (cc_end >= cols) cc_end = cols - 1;

            int span = cc_end - cc_start + 1;
            size_t vspan = __riscv_vsetvl_e32m1((size_t)span);

            for (int rr = nr - 1; rr <= nr + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols + cc_start;
                vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vspan);
                vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vspan);
                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, zero, vspan);
                int lane0 = 0;
                __riscv_vse32_v_i32m1(&lane0, red, 1);
                gain += lane0;
            }

            if (gain > best_gain) {
                best_gain = gain;
                best_k = k;
            }
        }

        if (best_k < 0) {
            break;
        }

        flag[best_k] = 1;
        budget -= best_k;
        r += dr[best_k];
        c += dc[best_k];
        total += best_gain;
    }

    return total;
}
