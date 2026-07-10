/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5090
 * Dataset record id: teacher::codenet_c7bce3c17e5daf5c_variant_b::grounded_direct_v1
 * sample_id: codenet_c7bce3c17e5daf5c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
void update_multilevel_tile(
    float *levels,
    const int *offsets,
    const int *rows_per_level,
    const int *cols_per_level,
    const int *strides,
    int level_count,
    int row,
    int col,
    float delta)
{
    int level = 0;
    while (level < level_count) {
        int rows = rows_per_level[level];
        int cols = cols_per_level[level];
        int stride = strides[level];

        if (row < 0 || col < 0 || row >= rows || col >= cols) {
            break;
        }

        float *grid = levels + offsets[level];
        grid[row * stride + col] += delta;

        int tile_r = (row / 2) * 2;
        int tile_c = (col / 2) * 2;
        int rr = tile_r;
        while (rr < tile_r + 2 && rr < rows) {
            int cc = tile_c;
            while (cc < tile_c + 2 && cc < cols) {
                if (rr != row || cc != col) {
                    grid[rr * stride + cc] += delta * 0.125f;
                }
                cc++;
            }
            rr++;
        }

        row >>= 1;
        col >>= 1;
        delta *= 0.5f;
        level++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_multilevel_tile(float *levels, const int *offsets,
                            const int *rows_per_level,
                            const int *cols_per_level, const int *strides,
                            int level_count, int row, int col, float delta)
{
    for (int level = 0; level < level_count; level++) {
        int rows = rows_per_level[level];
        int cols = cols_per_level[level];
        int stride = strides[level];

        if (row < 0 || col < 0 || row >= rows || col >= cols) {
            break;
        }

        float *grid = levels + offsets[level];
        grid[row * stride + col] += delta;

        int tile_r = row & ~1;
        int tile_c = col & ~1;
        int tile_rows = rows - tile_r;
        if (tile_rows > 2) {
            tile_rows = 2;
        }
        int tile_cols = cols - tile_c;
        if (tile_cols > 2) {
            tile_cols = 2;
        }

        float neighbor_delta = delta * 0.125f;
        int local_col = col - tile_c;

        if (tile_cols == 2) {
            size_t vl = 2;
            float *row0 = grid + tile_r * stride + tile_c;
            if (tile_r != row) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(row0, vl);
                v = __riscv_vfadd_vf_f32m1(v, neighbor_delta, vl);
                __riscv_vse32_v_f32m1(row0, v, vl);
            } else {
                row0[1 - local_col] += neighbor_delta;
            }
            if (tile_rows == 2) {
                float *row1 = row0 + stride;
                if (tile_r + 1 != row) {
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row1, vl);
                    v = __riscv_vfadd_vf_f32m1(v, neighbor_delta, vl);
                    __riscv_vse32_v_f32m1(row1, v, vl);
                } else {
                    row1[1 - local_col] += neighbor_delta;
                }
            }
        } else {
            int idx0 = tile_r * stride + tile_c;
            if (tile_r != row) {
                grid[idx0] += neighbor_delta;
            }
            if (tile_rows == 2) {
                int idx1 = idx0 + stride;
                if (tile_r + 1 != row) {
                    grid[idx1] += neighbor_delta;
                }
            }
        }

        row >>= 1;
        col >>= 1;
        delta *= 0.5f;
    }
}
