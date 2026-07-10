/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6940
 * Dataset record id: teacher::codenet_882b9a6122a67bb3_variant_b::grounded_direct_v1
 * sample_id: codenet_882b9a6122a67bb3_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void propagate_min_cost_frontier(int rows, int cols,
                                 const int cost[rows][cols],
                                 int best[rows][cols],
                                 int parent_row[rows][cols],
                                 int parent_col[rows][cols],
                                 unsigned char settled[rows][cols]) {
    const int inf = 1000000000;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            best[r][c] = inf;
            parent_row[r][c] = -1;
            parent_col[r][c] = -1;
            settled[r][c] = 0;
        }
    }

    best[0][0] = cost[0][0];
    parent_row[0][0] = 0;
    parent_col[0][0] = 0;

    for (int step = 0; step < rows * cols; ++step) {
        int min_value = inf;
        int min_r = -1;
        int min_c = -1;

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!settled[r][c] && best[r][c] < min_value) {
                    min_value = best[r][c];
                    min_r = r;
                    min_c = c;
                }
            }
        }

        if (min_r < 0) {
            break;
        }
        settled[min_r][min_c] = 1;

        if (min_r > 0) {
            int nr = min_r - 1;
            int nc = min_c;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }

        if (min_r + 1 < rows) {
            int nr = min_r + 1;
            int nc = min_c;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }

        if (min_c > 0) {
            int nr = min_r;
            int nc = min_c - 1;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }

        if (min_c + 1 < cols) {
            int nr = min_r;
            int nc = min_c + 1;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void propagate_min_cost_frontier(int rows, int cols,
                                 const int cost[rows][cols],
                                 int best[rows][cols],
                                 int parent_row[rows][cols],
                                 int parent_col[rows][cols],
                                 unsigned char settled[rows][cols])
{
    const int inf = 1000000000;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(inf, vl);
            const vint32m1_t v_neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            const size_t vl8 = __riscv_vsetvl_e8m1(vl);
            const vuint8m1_t v_zero = __riscv_vmv_v_x_u8m1(0, vl8);

            __riscv_vse32_v_i32m1(&best[r][c], v_inf, vl);
            __riscv_vse32_v_i32m1(&parent_row[r][c], v_neg1, vl);
            __riscv_vse32_v_i32m1(&parent_col[r][c], v_neg1, vl);
            __riscv_vse8_v_u8m1(&settled[r][c], v_zero, vl8);

            c += (int)vl;
        }
    }

    best[0][0] = cost[0][0];
    parent_row[0][0] = 0;
    parent_col[0][0] = 0;

    for (int step = 0; step < rows * cols; ++step) {
        int min_value = inf;
        int min_r = -1;
        int min_c = -1;

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!settled[r][c] && best[r][c] < min_value) {
                    min_value = best[r][c];
                    min_r = r;
                    min_c = c;
                }
            }
        }

        if (min_r < 0) {
            break;
        }
        settled[min_r][min_c] = 1;

        if (min_r > 0) {
            int nr = min_r - 1;
            int nc = min_c;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }

        if (min_r + 1 < rows) {
            int nr = min_r + 1;
            int nc = min_c;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }

        if (min_c > 0) {
            int nr = min_r;
            int nc = min_c - 1;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }

        if (min_c + 1 < cols) {
            int nr = min_r;
            int nc = min_c + 1;
            if (!settled[nr][nc] && best[min_r][min_c] <= inf - cost[nr][nc]) {
                int candidate = best[min_r][min_c] + cost[nr][nc];
                if (candidate < best[nr][nc]) {
                    best[nr][nc] = candidate;
                    parent_row[nr][nc] = min_r;
                    parent_col[nr][nc] = min_c;
                }
            }
        }
    }
}
