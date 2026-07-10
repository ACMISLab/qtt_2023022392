/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2333
 * Dataset record id: teacher::codenet_54b41ca015c02303_variant_b::grounded_direct_v1
 * sample_id: codenet_54b41ca015c02303_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void initialize_frontier_from_grid(const float *grid, int rows, int cols,
                                   float *key, int *near_idx, unsigned char *visited) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *row_ptr = grid + r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            visited[idx] = 0;
            near_idx[idx] = idx;

            float block_sum = 0.0f;
            int block_count = 0;
            for (int br = r; br < r + 2 && br < rows; ++br) {
                const float *block_row = grid + br * cols;
                for (int bc = c; bc < c + 2 && bc < cols; ++bc) {
                    block_sum += block_row[bc];
                    ++block_count;
                }
            }

            float edge_bias = 0.0f;
            if (r > 0) {
                edge_bias += 0.5f * grid[(r - 1) * cols + c];
            }
            if (c > 0) {
                edge_bias += 0.5f * row_ptr[c - 1];
            }

            key[idx] = block_sum / (float)block_count + edge_bias;
        }
    }

    key[0] = 0.0f;
    near_idx[0] = 0;

    for (int c = 1; c < cols; ++c) {
        near_idx[c] = c - 1;
    }

    for (int r = 1; r < rows; ++r) {
        int idx = r * cols;
        near_idx[idx] = idx - cols;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialize_frontier_from_grid(const float *grid, int rows, int cols, float *key, int *near_idx, unsigned char *visited)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        visited[idx] = 0;
        near_idx[idx] = idx;
    }

    for (int r = 0; r < rows; ++r) {
        const float *row_ptr = grid + r * cols;
        const float *up_ptr = (r > 0) ? (grid + (r - 1) * cols) : (const float *)0;
        const float *next_ptr = (r + 1 < rows) ? (grid + (r + 1) * cols) : (const float *)0;
        int row_base = r * cols;

        {
            float block_sum = row_ptr[0];
            int block_count = 1;
            if (cols > 1) {
                block_sum += row_ptr[1];
                ++block_count;
            }
            if (next_ptr) {
                block_sum += next_ptr[0];
                ++block_count;
                if (cols > 1) {
                    block_sum += next_ptr[1];
                    ++block_count;
                }
            }
            float edge_bias = (up_ptr ? (0.5f * up_ptr[0]) : 0.0f);
            key[row_base] = block_sum / (float)block_count + edge_bias;
        }

        float inv_count = next_ptr ? 0.25f : 0.5f;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vfloat32m1_t cur = __riscv_vle32_v_f32m1(row_ptr + c, vl);
            vfloat32m1_t cur_r = __riscv_vle32_v_f32m1(row_ptr + c + 1, vl);
            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(cur, cur_r, vl);

            if (next_ptr) {
                vfloat32m1_t nxt = __riscv_vle32_v_f32m1(next_ptr + c, vl);
                vfloat32m1_t nxt_r = __riscv_vle32_v_f32m1(next_ptr + c + 1, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, nxt, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, nxt_r, vl);
            }

            vfloat32m1_t left = __riscv_vle32_v_f32m1(row_ptr + c - 1, vl);
            vfloat32m1_t edge = __riscv_vfmul_vf_f32m1(left, 0.5f, vl);
            if (up_ptr) {
                vfloat32m1_t up = __riscv_vle32_v_f32m1(up_ptr + c, vl);
                vfloat32m1_t up_half = __riscv_vfmul_vf_f32m1(up, 0.5f, vl);
                edge = __riscv_vfadd_vv_f32m1(edge, up_half, vl);
            }

            vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv_count, vl);
            vfloat32m1_t out = __riscv_vfadd_vv_f32m1(avg, edge, vl);
            __riscv_vse32_v_f32m1(key + row_base + c, out, vl);

            c += (int)vl;
        }

        if (cols > 1) {
            int lc = cols - 1;
            float block_sum = row_ptr[lc];
            int block_count = 1;
            if (next_ptr) {
                block_sum += next_ptr[lc];
                ++block_count;
            }
            float edge_bias = 0.5f * row_ptr[lc - 1];
            if (up_ptr) {
                edge_bias += 0.5f * up_ptr[lc];
            }
            key[row_base + lc] = block_sum / (float)block_count + edge_bias;
        }
    }

    key[0] = 0.0f;
    near_idx[0] = 0;

    for (int c = 1; c < cols; ++c) {
        near_idx[c] = c - 1;
    }

    for (int r = 1; r < rows; ++r) {
        int idx = r * cols;
        near_idx[idx] = idx - cols;
    }
}
