/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1148
 * Dataset record id: teacher::codenet_28b0198006f5cfc0_variant_b::grounded_direct_v1
 * sample_id: codenet_28b0198006f5cfc0_variant_b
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
int fill_block_sum_grid(int start_row, int start_col, int rows, int cols,
                        int block_h, int block_w, int *grid,
                        const int *row_target, const int *col_target,
                        const int *block_target, int max_value) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_value <= 0) {
        return 0;
    }
    if (rows % block_h != 0 || cols % block_w != 0) {
        return 0;
    }

    int blocks_per_row = cols / block_w;

    for (int i = start_row; i < rows; ++i) {
        int j_begin = (i == start_row) ? start_col : 0;
        for (int j = j_begin; j < cols; ++j) {
            int idx = i * cols + j;
            if (grid[idx] != 0) {
                continue;
            }

            int block_id = (i / block_h) * blocks_per_row + (j / block_w);

            for (int v = 1; v <= max_value; ++v) {
                grid[idx] = v;

                int row_sum = 0;
                int row_free = 0;
                for (int c = 0; c < cols; ++c) {
                    int cell = grid[i * cols + c];
                    if (cell == 0) {
                        row_free++;
                    } else {
                        row_sum += cell;
                    }
                }
                if (row_sum > row_target[i] ||
                    row_sum + row_free > row_target[i] ||
                    row_sum + row_free * max_value < row_target[i]) {
                    grid[idx] = 0;
                    continue;
                }

                int col_sum = 0;
                int col_free = 0;
                for (int r = 0; r < rows; ++r) {
                    int cell = grid[r * cols + j];
                    if (cell == 0) {
                        col_free++;
                    } else {
                        col_sum += cell;
                    }
                }
                if (col_sum > col_target[j] ||
                    col_sum + col_free > col_target[j] ||
                    col_sum + col_free * max_value < col_target[j]) {
                    grid[idx] = 0;
                    continue;
                }

                int br0 = (i / block_h) * block_h;
                int bc0 = (j / block_w) * block_w;
                int block_sum = 0;
                int block_free = 0;
                for (int r = br0; r < br0 + block_h; ++r) {
                    for (int c = bc0; c < bc0 + block_w; ++c) {
                        int cell = grid[r * cols + c];
                        if (cell == 0) {
                            block_free++;
                        } else {
                            block_sum += cell;
                        }
                    }
                }
                if (block_sum > block_target[block_id] ||
                    block_sum + block_free > block_target[block_id] ||
                    block_sum + block_free * max_value < block_target[block_id]) {
                    grid[idx] = 0;
                    continue;
                }

                if (fill_block_sum_grid(i, j + 1, rows, cols, block_h, block_w,
                                        grid, row_target, col_target, block_target, max_value)) {
                    return 1;
                }

                grid[idx] = 0;
            }

            return 0;
        }
    }

    for (int i = 0; i < rows; ++i) {
        int sum = 0;
        for (int j = 0; j < cols; ++j) {
            int cell = grid[i * cols + j];
            if (cell == 0) {
                return 0;
            }
            sum += cell;
        }
        if (sum != row_target[i]) {
            return 0;
        }
    }

    for (int j = 0; j < cols; ++j) {
        int sum = 0;
        for (int i = 0; i < rows; ++i) {
            sum += grid[i * cols + j];
        }
        if (sum != col_target[j]) {
            return 0;
        }
    }

    for (int br = 0; br < rows / block_h; ++br) {
        for (int bc = 0; bc < cols / block_w; ++bc) {
            int block_id = br * blocks_per_row + bc;
            int sum = 0;
            for (int r = br * block_h; r < (br + 1) * block_h; ++r) {
                for (int c = bc * block_w; c < (bc + 1) * block_w; ++c) {
                    sum += grid[r * cols + c];
                }
            }
            if (sum != block_target[block_id]) {
                return 0;
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_block_sum_grid(int start_row, int start_col, int rows, int cols, int block_h, int block_w, int *grid, const int *row_target, const int *col_target, const int *block_target, int max_value)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_value <= 0) {
        return 0;
    }
    if (rows % block_h != 0 || cols % block_w != 0) {
        return 0;
    }

    int blocks_per_row = cols / block_w;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = start_row; i < rows; ++i) {
        int j_begin = (i == start_row) ? start_col : 0;
        for (int j = j_begin; j < cols; ++j) {
            int idx = i * cols + j;
            if (grid[idx] != 0) {
                continue;
            }

            int block_id = (i / block_h) * blocks_per_row + (j / block_w);

            for (int v = 1; v <= max_value; ++v) {
                grid[idx] = v;

                int row_sum = 0;
                {
                    const int32_t *p = (const int32_t *)(grid + i * cols);
                    vint32m1_t vacc = vzero;
                    for (int off = 0; off < cols; off += (int)vlmax) {
                        int remaining = cols - off;
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                        vint32m1_t vec = __riscv_vle32_v_i32m1_m(m, p + off, vlmax);
                        vec = __riscv_vmerge_vvm_i32m1(vzero, vec, m, vlmax);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vec, vlmax);
                    }

                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                    __riscv_vse32_v_i32m1((int32_t *)&row_sum, red, 1);
                }

                int row_free = 0;
                for (int c = 0; c < cols; ++c) {
                    if (grid[i * cols + c] == 0) {
                        row_free++;
                    }
                }

                if (row_sum > row_target[i] ||
                    row_sum + row_free > row_target[i] ||
                    row_sum + row_free * max_value < row_target[i]) {
                    grid[idx] = 0;
                    continue;
                }

                int col_sum = 0;
                int col_free = 0;
                for (int r = 0; r < rows; ++r) {
                    int cell = grid[r * cols + j];
                    if (cell == 0) {
                        col_free++;
                    }
                    col_sum += cell;
                }

                if (col_sum > col_target[j] ||
                    col_sum + col_free > col_target[j] ||
                    col_sum + col_free * max_value < col_target[j]) {
                    grid[idx] = 0;
                    continue;
                }

                int br0 = (i / block_h) * block_h;
                int bc0 = (j / block_w) * block_w;

                int block_sum = 0;
                for (int r = br0; r < br0 + block_h; ++r) {
                    const int32_t *p = (const int32_t *)(grid + r * cols + bc0);
                    vint32m1_t vacc = vzero;
                    for (int off = 0; off < block_w; off += (int)vlmax) {
                        int remaining = block_w - off;
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                        vint32m1_t vec = __riscv_vle32_v_i32m1_m(m, p + off, vlmax);
                        vec = __riscv_vmerge_vvm_i32m1(vzero, vec, m, vlmax);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vec, vlmax);
                    }

                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                    int32_t tmp = 0;
                    __riscv_vse32_v_i32m1(&tmp, red, 1);
                    block_sum += (int)tmp;
                }

                int block_free = 0;
                for (int r = br0; r < br0 + block_h; ++r) {
                    for (int c = bc0; c < bc0 + block_w; ++c) {
                        if (grid[r * cols + c] == 0) {
                            block_free++;
                        }
                    }
                }

                if (block_sum > block_target[block_id] ||
                    block_sum + block_free > block_target[block_id] ||
                    block_sum + block_free * max_value < block_target[block_id]) {
                    grid[idx] = 0;
                    continue;
                }

                if (fill_block_sum_grid(i, j + 1, rows, cols, block_h, block_w,
                                        grid, row_target, col_target, block_target, max_value)) {
                    return 1;
                }

                grid[idx] = 0;
            }

            return 0;
        }
    }

    for (int i = 0; i < rows; ++i) {
        int sum = 0;
        {
            const int32_t *p = (const int32_t *)(grid + i * cols);
            vint32m1_t vacc = vzero;
            for (int off = 0; off < cols; off += (int)vlmax) {
                int remaining = cols - off;
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                vint32m1_t vec = __riscv_vle32_v_i32m1_m(m, p + off, vlmax);
                vec = __riscv_vmerge_vvm_i32m1(vzero, vec, m, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, vec, vlmax);
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)&sum, red, 1);
        }

        for (int j = 0; j < cols; ++j) {
            if (grid[i * cols + j] == 0) {
                return 0;
            }
        }

        if (sum != row_target[i]) {
            return 0;
        }
    }

    for (int j = 0; j < cols; ++j) {
        int sum = 0;
        for (int i = 0; i < rows; ++i) {
            sum += grid[i * cols + j];
        }
        if (sum != col_target[j]) {
            return 0;
        }
    }

    for (int br = 0; br < rows / block_h; ++br) {
        for (int bc = 0; bc < cols / block_w; ++bc) {
            int block_id = br * blocks_per_row + bc;
            int sum = 0;
            int r0 = br * block_h;
            int c0 = bc * block_w;

            for (int r = r0; r < r0 + block_h; ++r) {
                const int32_t *p = (const int32_t *)(grid + r * cols + c0);
                vint32m1_t vacc = vzero;
                for (int off = 0; off < block_w; off += (int)vlmax) {
                    int remaining = block_w - off;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                    vint32m1_t vec = __riscv_vle32_v_i32m1_m(m, p + off, vlmax);
                    vec = __riscv_vmerge_vvm_i32m1(vzero, vec, m, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vec, vlmax);
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t tmp = 0;
                __riscv_vse32_v_i32m1(&tmp, red, 1);
                sum += (int)tmp;
            }

            if (sum != block_target[block_id]) {
                return 0;
            }
        }
    }

    return 1;
}
