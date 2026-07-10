/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1815
 * Dataset record id: teacher::codenet_413e109e86bd8061_variant_b::grounded_direct_v1
 * sample_id: codenet_413e109e86bd8061_variant_b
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
void merge_row_blocks_with_neighbor_sum(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int block = 0;
    while (block < rows) {
        int block_end = block + 2;
        if (block_end > rows) {
            block_end = rows;
        }

        int r = block;
        while (r < block_end) {
            int split = (cols + 1) / 2;
            int p1 = 0;
            int p2 = split;
            int c = 0;
            int row_base = r * cols;

            while (p1 < split && p2 < cols) {
                int left = src[row_base + p1];
                int right = src[row_base + p2];

                int left_score = left;
                int right_score = right;

                if (r > 0) {
                    left_score += src[(r - 1) * cols + p1];
                    right_score += src[(r - 1) * cols + p2];
                }
                if (r + 1 < rows) {
                    left_score += src[(r + 1) * cols + p1];
                    right_score += src[(r + 1) * cols + p2];
                }

                if (left_score <= right_score) {
                    dst[row_base + c] = left;
                    p1++;
                } else {
                    dst[row_base + c] = right;
                    p2++;
                }
                c++;
            }

            while (p1 < split) {
                dst[row_base + c] = src[row_base + p1];
                p1++;
                c++;
            }

            while (p2 < cols) {
                dst[row_base + c] = src[row_base + p2];
                p2++;
                c++;
            }

            r++;
        }

        block = block_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_row_blocks_with_neighbor_sum(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int block = 0;
    while (block < rows) {
        int block_end = block + 2;
        if (block_end > rows) {
            block_end = rows;
        }

        for (int r = block; r < block_end; ++r) {
            int split = (cols + 1) / 2;
            int p1 = 0;
            int p2 = split;
            int c = 0;
            int row_base = r * cols;

            const int *row = src + row_base;
            int *out = dst + row_base;
            const int *up = (r > 0) ? (src + (r - 1) * cols) : (const int *)0;
            const int *dn = (r + 1 < rows) ? (src + (r + 1) * cols) : (const int *)0;

            while (p1 < split && p2 < cols) {
                int left = row[p1];
                int right = row[p2];

                int left_score = left;
                int right_score = right;

                if (up) {
                    left_score += up[p1];
                    right_score += up[p2];
                }
                if (dn) {
                    left_score += dn[p1];
                    right_score += dn[p2];
                }

                if (left_score <= right_score) {
                    out[c++] = left;
                    p1++;
                } else {
                    out[c++] = right;
                    p2++;
                }
            }

            while (p1 < split) {
                int rem = split - p1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                const int32_t *in_ptr = (const int32_t *)(row + p1);
                vint32m1_t v = __riscv_vle32_v_i32m1(in_ptr, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out + c), v, vl);
                p1 += (int)vl;
                c += (int)vl;
            }

            while (p2 < cols) {
                int rem = cols - p2;
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                const int32_t *in_ptr = (const int32_t *)(row + p2);
                vint32m1_t v = __riscv_vle32_v_i32m1(in_ptr, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out + c), v, vl);
                p2 += (int)vl;
                c += (int)vl;
            }
        }

        block = block_end;
    }
}
