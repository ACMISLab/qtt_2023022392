/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5267
 * Dataset record id: teacher::codenet_d172113f80c94842_variant_b::grounded_direct_v1
 * sample_id: codenet_d172113f80c94842_variant_b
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
int find_min_neighborhood_sum(const int *grid, int rows, int cols, int radius,
                              int *out_row, int *out_col, long long *out_sum)
{
    if (grid == 0 || out_row == 0 || out_col == 0 || out_sum == 0) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }
    if (rows < 2 * radius + 1 || cols < 2 * radius + 1) {
        return 0;
    }

    int found = 0;
    long long best_sum = 0;

    for (int i = radius; i < rows - radius; ++i) {
        for (int j = radius; j < cols - radius; ++j) {
            long long local_sum = 0;

            for (int di = -radius; di <= radius; ++di) {
                int base = (i + di) * cols + (j - radius);
                for (int dj = 0; dj < 2 * radius + 1; ++dj) {
                    local_sum += grid[base + dj];
                }
            }

            if (!found || local_sum < best_sum) {
                found = 1;
                best_sum = local_sum;
                *out_row = i;
                *out_col = j;
            }
        }
    }

    if (!found) {
        return 0;
    }

    *out_sum = best_sum;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_neighborhood_sum(const int *grid, int rows, int cols, int radius, int *out_row, int *out_col, long long *out_sum)
{
    if (grid == 0 || out_row == 0 || out_col == 0 || out_sum == 0) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }
    if (rows < 2 * radius + 1 || cols < 2 * radius + 1) {
        return 0;
    }

    int found = 0;
    long long best_sum = 0;
    int window = 2 * radius + 1;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)window);
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);

    for (int i = radius; i < rows - radius; ++i) {
        for (int j = radius; j < cols - radius; ++j) {
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int di = -radius; di <= radius; ++di) {
                const int *row_ptr = grid + (i + di) * cols + (j - radius);
                int remaining = window;
                int offset = 0;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + offset, vl);
                    vacc = __riscv_vwmacc_vx_i64m2(vacc, 1, v, vl);

                    offset += (int)vl;
                    remaining -= (int)vl;
                }
            }

            size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl64);
            long long local_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

            if (!found || local_sum < best_sum) {
                found = 1;
                best_sum = local_sum;
                *out_row = i;
                *out_col = j;
            }
        }
    }

    if (!found) {
        return 0;
    }

    *out_sum = best_sum;
    return 1;
}
