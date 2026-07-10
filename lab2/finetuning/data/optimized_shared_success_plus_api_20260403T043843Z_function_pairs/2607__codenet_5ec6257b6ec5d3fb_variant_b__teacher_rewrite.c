/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2607
 * Dataset record id: teacher::codenet_5ec6257b6ec5d3fb_variant_b::grounded_direct_v1
 * sample_id: codenet_5ec6257b6ec5d3fb_variant_b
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
int compute_block_target_histogram(const int *matrix, int rows, int cols, int stride,
                                   int block_rows, int block_cols, int target,
                                   int *out_counts, int out_stride)
{
    if (!matrix || !out_counts) return 0;
    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) return 0;
    if (stride < cols || out_stride <= 0) return 0;

    int out_r = 0;
    for (int r = 0; r + block_rows <= rows; r += block_rows) {
        int out_c = 0;
        for (int c0 = 0; c0 + block_cols <= cols; c0 += block_cols) {
            int block_sum = 0;
            for (int i = 0; i < block_rows; ++i) {
                const int *row_ptr = matrix + (r + i) * stride + c0;
                for (int j = 0; j < block_cols; ++j) {
                    block_sum += row_ptr[j];
                }
            }

            int cnt = 0;
            for (int c = 0; c <= 9; ++c) {
                for (int d = 0; d <= 9; ++d) {
                    if (block_sum + c + d == target) {
                        ++cnt;
                    }
                }
            }

            out_counts[out_r * out_stride + out_c] = cnt;
            ++out_c;
        }
        ++out_r;
    }

    return out_r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_target_histogram(const int *matrix, int rows, int cols, int stride, int block_rows, int block_cols, int target, int *out_counts, int out_stride)
{
    if (!matrix || !out_counts) return 0;
    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) return 0;
    if (stride < cols || out_stride <= 0) return 0;

    const int out_rows = rows / block_rows;
    const int out_cols = cols / block_cols;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br < out_rows; ++br) {
        int *out_row = out_counts + br * out_stride;
        const int r0 = br * block_rows;
        for (int bc = 0; bc < out_cols; ++bc) {
            const int c0 = bc * block_cols;

            vint32m1_t vacc = vzero;
            for (int i = 0; i < block_rows; ++i) {
                const int32_t *row_ptr = (const int32_t *)(matrix + (r0 + i) * stride + c0);
                int j = 0;
                while (j < block_cols) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - j));
                    const vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + j, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    j += (int)vl;
                }
            }

            const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            const int block_sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

            const int s = target - block_sum;
            int cnt;
            if ((unsigned)s <= 18u) {
                cnt = (s <= 9) ? (s + 1) : (19 - s);
            } else {
                cnt = 0;
            }
            out_row[bc] = cnt;
        }
    }

    return out_rows;
}
