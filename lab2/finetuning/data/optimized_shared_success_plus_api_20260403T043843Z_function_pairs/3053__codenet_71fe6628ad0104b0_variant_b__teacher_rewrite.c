/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3053
 * Dataset record id: teacher::codenet_71fe6628ad0104b0_variant_b::grounded_direct_v1
 * sample_id: codenet_71fe6628ad0104b0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int build_block_pascal_value(int rows, int cols, const int input[rows][cols], int n, int r, int table[rows][cols]) {
    if (rows <= 0 || cols <= 0 || n < 0 || r < 0) {
        return 0;
    }

    int limit = rows < cols ? rows : cols;
    if (n >= limit || r > n) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            table[i][j] = 0;
        }
    }

    for (int i = 0; i < limit; ++i) {
        int block_sum = 0;
        int block_count = 0;
        int row_max = (i + 1 < rows) ? (i + 1) : i;

        for (int rr = i; rr <= row_max; ++rr) {
            int col_max = (cols > 1) ? 1 : 0;
            for (int cc = 0; cc <= col_max; ++cc) {
                block_sum += input[rr][cc];
                ++block_count;
            }
        }
        table[i][0] = 1 + (block_count > 0 ? block_sum / block_count : 0);

        block_sum = 0;
        block_count = 0;
        int col0 = (i > 0) ? (i - 1) : i;
        int col1 = (i + 1 < cols) ? (i + 1) : i;

        for (int rr = (i > 0) ? (i - 1) : i; rr <= row_max; ++rr) {
            for (int cc = col0; cc <= col1; ++cc) {
                block_sum += input[rr][cc];
                ++block_count;
            }
        }
        table[i][i] = 1 + (block_count > 0 ? block_sum / block_count : 0);
    }

    for (int j = 1; j < limit; ++j) {
        for (int k = 1; k < j; ++k) {
            int patch = 0;
            for (int rr = j - 1; rr <= j; ++rr) {
                for (int cc = k - 1; cc <= k; ++cc) {
                    patch += input[rr][cc];
                }
            }
            table[j][k] = table[j - 1][k - 1] + table[j - 1][k] + (patch % 3);
        }
    }

    return table[n][r];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_pascal_value(int rows, int cols, const int input[rows][cols], int n,
                             int r, int table[rows][cols])
{
    if (rows <= 0 || cols <= 0 || n < 0 || r < 0) {
        return 0;
    }

    int limit = rows < cols ? rows : cols;
    if (n >= limit || r > n) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ++i) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            __riscv_vse32_v_i32m1(&table[i][j], vzero, vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < limit; ++i) {
        int block_sum = 0;
        int block_count = 0;
        int row_max = (i + 1 < rows) ? (i + 1) : i;

        for (int rr = i; rr <= row_max; ++rr) {
            int col_max = (cols > 1) ? 1 : 0;
            for (int cc = 0; cc <= col_max; ++cc) {
                block_sum += input[rr][cc];
                ++block_count;
            }
        }
        table[i][0] = 1 + (block_count > 0 ? block_sum / block_count : 0);

        block_sum = 0;
        block_count = 0;
        int col0 = (i > 0) ? (i - 1) : i;
        int col1 = (i + 1 < cols) ? (i + 1) : i;

        for (int rr = (i > 0) ? (i - 1) : i; rr <= row_max; ++rr) {
            for (int cc = col0; cc <= col1; ++cc) {
                block_sum += input[rr][cc];
                ++block_count;
            }
        }
        table[i][i] = 1 + (block_count > 0 ? block_sum / block_count : 0);
    }

    for (int j = 1; j < limit; ++j) {
        for (int k = 1; k < j; ++k) {
            int patch = 0;
            for (int rr = j - 1; rr <= j; ++rr) {
                for (int cc = k - 1; cc <= k; ++cc) {
                    patch += input[rr][cc];
                }
            }
            table[j][k] = table[j - 1][k - 1] + table[j - 1][k] + (patch % 3);
        }
    }

    return table[n][r];
}
