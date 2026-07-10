/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4276
 * Dataset record id: teacher::codenet_a446c1310a130837_variant_b::grounded_direct_v1
 * sample_id: codenet_a446c1310a130837_variant_b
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
void bead_gravity_block_accumulate(const int *heights, int rows, int cols, int block_size, int *grid, int *block_sum_map) {
    int i, j, r, c;

    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    for (i = 0; i < rows * cols; ++i) {
        grid[i] = 0;
        block_sum_map[i] = 0;
    }

    for (i = 0; i < rows; ++i) {
        int h = heights[i];
        if (h < 0) {
            h = 0;
        } else if (h > cols) {
            h = cols;
        }
        for (j = 0; j < h; ++j) {
            grid[i * cols + j] = 1;
        }
    }

    for (j = 0; j < cols; ++j) {
        int count = 0;
        for (i = 0; i < rows; ++i) {
            count += grid[i * cols + j];
            grid[i * cols + j] = 0;
        }
        for (i = rows - count; i < rows; ++i) {
            if (i >= 0) {
                grid[i * cols + j] = 1;
            }
        }
    }

    for (r = 0; r < rows; r += block_size) {
        int r_end = r + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (c = 0; c < cols; c += block_size) {
            int c_end = c + block_size;
            int sum = 0;
            if (c_end > cols) {
                c_end = cols;
            }

            for (i = r; i < r_end; ++i) {
                for (j = c; j < c_end; ++j) {
                    sum += grid[i * cols + j];
                }
            }

            for (i = r; i < r_end; ++i) {
                for (j = c; j < c_end; ++j) {
                    block_sum_map[i * cols + j] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bead_gravity_block_accumulate(const int *heights, int rows, int cols, int block_size, int *grid, int *block_sum_map)
{
    int i, j, r, c;

    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(grid + idx, vz, vl);
            __riscv_vse32_v_i32m1(block_sum_map + idx, vz, vl);
            idx += (int)vl;
        }
    }

    for (i = 0; i < rows; ++i) {
        int h = heights[i];
        if (h < 0) {
            h = 0;
        } else if (h > cols) {
            h = cols;
        }

        j = 0;
        while (j < h) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - j));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(grid + i * cols + j, vone, vl);
            j += (int)vl;
        }
    }

    for (j = 0; j < cols; ++j) {
        ptrdiff_t col_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)rows);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (i = 0; i < rows; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
            const int *base = grid + i * cols + j;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, col_stride, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)base, col_stride, vz, vl);

            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int count = __riscv_vmv_x_s_i32m1_i32(vred);
        int start = rows - count;

        for (i = start; i < rows; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
            int *base = grid + i * cols + j;
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)base, col_stride, vone, vl);
            i += (int)vl;
        }
    }

    for (r = 0; r < rows; r += block_size) {
        int r_end = r + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (c = 0; c < cols; c += block_size) {
            int c_end = c + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            int width = c_end - c;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (i = r; i < r_end; ++i) {
                const int *row = grid + i * cols;
                for (j = c; j < c_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row + j, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    j += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int sum = __riscv_vmv_x_s_i32m1_i32(vred);

            for (i = r; i < r_end; ++i) {
                int *out_row = block_sum_map + i * cols;
                for (j = c; j < c_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - j));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(sum, vl);
                    __riscv_vse32_v_i32m1(out_row + j, vsum, vl);
                    j += (int)vl;
                }
            }
        }
    }
}
