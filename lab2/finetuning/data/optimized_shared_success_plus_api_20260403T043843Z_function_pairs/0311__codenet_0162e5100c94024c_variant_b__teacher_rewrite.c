/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0311
 * Dataset record id: teacher::codenet_0162e5100c94024c_variant_b::grounded_direct_v1
 * sample_id: codenet_0162e5100c94024c_variant_b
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
int smooth_matrix_blockwise(int *grid, int rows, int cols, int max_passes, int block_size) {
    if (!grid || rows < 3 || cols < 3 || max_passes <= 0) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 8;
    }

    for (int pass = 0; pass < max_passes; ++pass) {
        int changed = 0;

        for (int bi = 1; bi < rows - 1; bi += block_size) {
            int i_end = bi + block_size;
            if (i_end > rows - 1) {
                i_end = rows - 1;
            }

            for (int bj = 1; bj < cols - 1; bj += block_size) {
                int j_end = bj + block_size;
                if (j_end > cols - 1) {
                    j_end = cols - 1;
                }

                for (int i = bi; i < i_end; ++i) {
                    int row_base = i * cols;
                    for (int j = bj; j < j_end; ++j) {
                        int idx = row_base + j;
                        int sum = 0;

                        sum += grid[idx - cols - 1];
                        sum += grid[idx - cols];
                        sum += grid[idx - cols + 1];
                        sum += grid[idx - 1];
                        sum += grid[idx];
                        sum += grid[idx + 1];
                        sum += grid[idx + cols - 1];
                        sum += grid[idx + cols];
                        sum += grid[idx + cols + 1];

                        int target = sum / 9;
                        int current = grid[idx];

                        if (current < target) {
                            grid[idx] = current + 1;
                            changed = 1;
                        } else if (current > target) {
                            grid[idx] = current - 1;
                            changed = 1;
                        }
                    }
                }
            }
        }

        if (!changed) {
            return pass + 1;
        }
    }

    return max_passes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_blockwise(int *grid, int rows, int cols, int max_passes, int block_size)
{
    if (!grid || rows < 3 || cols < 3 || max_passes <= 0) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 8;
    }

    size_t vl3 = __riscv_vsetvl_e32m1(3);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl3);
    int sum_buf[1];

    for (int pass = 0; pass < max_passes; ++pass) {
        int changed = 0;

        for (int bi = 1; bi < rows - 1; bi += block_size) {
            int i_end = bi + block_size;
            if (i_end > rows - 1) {
                i_end = rows - 1;
            }

            for (int bj = 1; bj < cols - 1; bj += block_size) {
                int j_end = bj + block_size;
                if (j_end > cols - 1) {
                    j_end = cols - 1;
                }

                for (int i = bi; i < i_end; ++i) {
                    int row_base = i * cols;

                    for (int j = bj; j < j_end; ++j) {
                        int idx = row_base + j;

                        const int *up = grid + idx - cols - 1;
                        const int *mid = grid + idx - 1;
                        const int *down = grid + idx + cols - 1;

                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)up, vl3);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)mid, vl3);
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)down, vl3);

                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vmid, vl3);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl3);

                        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl3);
                        __riscv_vse32_v_i32m1((int32_t *)sum_buf, vred, 1);
                        int sum = sum_buf[0];

                        int target = sum / 9;
                        int current = grid[idx];

                        if (current < target) {
                            grid[idx] = current + 1;
                            changed = 1;
                        } else if (current > target) {
                            grid[idx] = current - 1;
                            changed = 1;
                        }
                    }
                }
            }
        }

        if (!changed) {
            return pass + 1;
        }
    }

    return max_passes;
}
