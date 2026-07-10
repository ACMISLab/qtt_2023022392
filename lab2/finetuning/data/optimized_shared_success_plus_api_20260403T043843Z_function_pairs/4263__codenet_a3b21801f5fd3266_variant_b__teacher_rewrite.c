/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4263
 * Dataset record id: teacher::codenet_a3b21801f5fd3266_variant_b::grounded_direct_v1
 * sample_id: codenet_a3b21801f5fd3266_variant_b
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
int count_weighted_block_hits(int rows, int cols,
                              const int matrix[rows][cols],
                              int block_h, int block_w, int target,
                              int block_sums[rows][cols]) {
    int i, j, bi, bj;
    int hits = 0;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            block_sums[i][j] = 0;
        }
    }

    if (block_h > rows || block_w > cols) {
        return 0;
    }

    for (i = 0; i <= rows - block_h; ++i) {
        for (j = 0; j <= cols - block_w; ++j) {
            int sum = 0;
            for (bi = 0; bi < block_h; ++bi) {
                for (bj = 0; bj < block_w; ++bj) {
                    sum += matrix[i + bi][j + bj];
                }
            }
            block_sums[i][j] = sum;
            if (i + j + sum == target) {
                ++hits;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_weighted_block_hits(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int target, int block_sums[rows][cols])
{
    int i, j, bi;
    int hits = 0;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (i = 0; i < rows; ++i) {
        int remaining = cols;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&block_sums[i][offset], vz, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    if (block_h > rows || block_w > cols) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (i = 0; i <= rows - block_h; ++i) {
        for (j = 0; j <= cols - block_w; ++j) {
            vint32m1_t vacc = vzero;
            for (bi = 0; bi < block_h; ++bi) {
                const int *row_ptr = &matrix[i + bi][j];
                int remaining = block_w;
                int offset = 0;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + offset), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    offset += (int)vl;
                    remaining -= (int)vl;
                }
            }
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t red_buf[1];
            __riscv_vse32_v_i32m1(red_buf, vred, 1);
            int sum = red_buf[0];
            block_sums[i][j] = sum;
            if (i + j + sum == target) {
                ++hits;
            }
        }
    }

    return hits;
}
