/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1773
 * Dataset record id: teacher::codenet_3f532bf5dd104e33_variant_b::grounded_direct_v1
 * sample_id: codenet_3f532bf5dd104e33_variant_b
 * split: train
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
int cycle_entry_neighbor_score(
    const int *next_row,
    const int *next_col,
    const int *grid,
    int rows,
    int cols,
    int start_row,
    int start_col)
{
    if (next_row == 0 || next_col == 0 || grid == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return -1;
    }

    int tortoise_row = start_row;
    int tortoise_col = start_col;
    int hare_row = start_row;
    int hare_col = start_col;

    int steps_left = rows * cols + 1;
    while (steps_left > 0) {
        int idx = tortoise_row * cols + tortoise_col;
        int nr = next_row[idx];
        int nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        tortoise_row = nr;
        tortoise_col = nc;

        idx = hare_row * cols + hare_col;
        nr = next_row[idx];
        nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        hare_row = nr;
        hare_col = nc;

        idx = hare_row * cols + hare_col;
        nr = next_row[idx];
        nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        hare_row = nr;
        hare_col = nc;

        if (tortoise_row == hare_row && tortoise_col == hare_col) {
            break;
        }
        steps_left--;
    }
    if (steps_left == 0) {
        return -1;
    }

    int seeker_row = start_row;
    int seeker_col = start_col;
    steps_left = rows * cols + 1;
    while ((seeker_row != hare_row || seeker_col != hare_col) && steps_left > 0) {
        int idx = seeker_row * cols + seeker_col;
        int nr = next_row[idx];
        int nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        seeker_row = nr;
        seeker_col = nc;

        idx = hare_row * cols + hare_col;
        nr = next_row[idx];
        nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        hare_row = nr;
        hare_col = nc;
        steps_left--;
    }
    if (seeker_row != hare_row || seeker_col != hare_col) {
        return -1;
    }

    int score = 0;
    int r = seeker_row - 1;
    while (r <= seeker_row + 1) {
        int c = seeker_col - 1;
        while (c <= seeker_col + 1) {
            if (r >= 0 && r < rows && c >= 0 && c < cols) {
                int dr = r - seeker_row;
                int dc = c - seeker_col;
                if (dr < 0) {
                    dr = -dr;
                }
                if (dc < 0) {
                    dc = -dc;
                }
                score += grid[r * cols + c] * (3 - dr - dc);
            }
            c++;
        }
        r++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cycle_entry_neighbor_score(const int *next_row, const int *next_col, const int *grid, int rows, int cols, int start_row, int start_col)
{
    if (next_row == 0 || next_col == 0 || grid == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return -1;
    }

    int tortoise_row = start_row;
    int tortoise_col = start_col;
    int hare_row = start_row;
    int hare_col = start_col;

    int steps_left = rows * cols + 1;
    while (steps_left > 0) {
        int idx = tortoise_row * cols + tortoise_col;
        int nr = next_row[idx];
        int nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        tortoise_row = nr;
        tortoise_col = nc;

        idx = hare_row * cols + hare_col;
        nr = next_row[idx];
        nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        hare_row = nr;
        hare_col = nc;

        idx = hare_row * cols + hare_col;
        nr = next_row[idx];
        nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        hare_row = nr;
        hare_col = nc;

        if (tortoise_row == hare_row && tortoise_col == hare_col) {
            break;
        }
        steps_left--;
    }
    if (steps_left == 0) {
        return -1;
    }

    int seeker_row = start_row;
    int seeker_col = start_col;
    steps_left = rows * cols + 1;
    while ((seeker_row != hare_row || seeker_col != hare_col) && steps_left > 0) {
        int idx = seeker_row * cols + seeker_col;
        int nr = next_row[idx];
        int nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        seeker_row = nr;
        seeker_col = nc;

        idx = hare_row * cols + hare_col;
        nr = next_row[idx];
        nc = next_col[idx];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            return -1;
        }
        hare_row = nr;
        hare_col = nc;
        steps_left--;
    }
    if (seeker_row != hare_row || seeker_col != hare_col) {
        return -1;
    }

    int score = 0;
    if (seeker_row > 0 && seeker_row + 1 < rows && seeker_col > 0 && seeker_col + 1 < cols) {
        const int *base = grid + (seeker_row - 1) * cols + (seeker_col - 1);
        const size_t vl = __riscv_vsetvl_e32m1(3);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

        static const int w_dr1[3] = {1, 2, 1};
        static const int w_dr0[3] = {2, 3, 2};
        const vint32m1_t vw1 = __riscv_vle32_v_i32m1(w_dr1, vl);
        const vint32m1_t vw0 = __riscv_vle32_v_i32m1(w_dr0, vl);

        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vv_i32m1(v, vw1, vl), vl);

        v = __riscv_vle32_v_i32m1(base + cols, vl);
        acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vv_i32m1(v, vw0, vl), vl);

        v = __riscv_vle32_v_i32m1(base + 2 * cols, vl);
        acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vv_i32m1(v, vw1, vl), vl);

        const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, zero, vl);
        __riscv_vse32_v_i32m1(&score, red, 1);
        return score;
    }

    for (int r = seeker_row - 1; r <= seeker_row + 1; r++) {
        for (int c = seeker_col - 1; c <= seeker_col + 1; c++) {
            if (r >= 0 && r < rows && c >= 0 && c < cols) {
                int dr = r - seeker_row;
                int dc = c - seeker_col;
                if (dr < 0) {
                    dr = -dr;
                }
                if (dc < 0) {
                    dc = -dc;
                }
                score += grid[r * cols + c] * (3 - dr - dc);
            }
        }
    }
    return score;
}
