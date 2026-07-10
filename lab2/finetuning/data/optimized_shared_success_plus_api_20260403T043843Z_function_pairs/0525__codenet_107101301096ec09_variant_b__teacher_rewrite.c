/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0525
 * Dataset record id: teacher::codenet_107101301096ec09_variant_b::grounded_direct_v1
 * sample_id: codenet_107101301096ec09_variant_b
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
int compute_block_activity(const int *matrix, int rows, int cols, int stride,
                           int block_h, int block_w,
                           long long *block_sums, int *visited_block_rows)
{
    if (!matrix || !block_sums || !visited_block_rows) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int block_rows = (rows + block_h - 1) / block_h;
    int block_cols = (cols + block_w - 1) / block_w;

    for (int br = 0; br < block_rows; ++br) {
        visited_block_rows[br] = 0;
        for (int bc = 0; bc < block_cols; ++bc) {
            block_sums[br * block_cols + bc] = 0;
        }
    }

    int active_blocks = 0;
    for (int br = 0; br < block_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < block_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            long long sum = 0;
            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * stride;
                for (int c = c0; c < c1; ++c) {
                    sum += row_ptr[c];
                }
            }

            block_sums[br * block_cols + bc] = sum;
            if (sum != 0) {
                visited_block_rows[br] = 1;
                ++active_blocks;
            }
        }
    }

    return active_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_activity(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, long long *block_sums, int *visited_block_rows)
{
    if (!matrix || !block_sums || !visited_block_rows) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int block_rows = (rows + block_h - 1) / block_h;
    int block_cols = (cols + block_w - 1) / block_w;

    for (int br = 0; br < block_rows; ++br) {
        visited_block_rows[br] = 0;
        for (int bc = 0; bc < block_cols; ++bc) {
            block_sums[br * block_cols + bc] = 0;
        }
    }

    int active_blocks = 0;

    for (int br = 0; br < block_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < block_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            long long sum = 0;
            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * stride + c0;
                int remaining = c1 - c0;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(v64, vzero, vl);
                    long partial = 0;
                    __riscv_vse64_v_i64m1(&partial, vsum, 1);

                    sum += (long long)partial;
                    row_ptr += (int)vl;
                    remaining -= (int)vl;
                }
            }

            block_sums[br * block_cols + bc] = sum;
            if (sum != 0) {
                visited_block_rows[br] = 1;
                ++active_blocks;
            }
        }
    }

    return active_blocks;
}
