/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2021
 * Dataset record id: teacher::codenet_492907ebabbad4a9_variant_b::grounded_direct_v1
 * sample_id: codenet_492907ebabbad4a9_variant_b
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
void merge_column_band_in_rows(int *matrix, int rows, int cols, int left, int right, int block_rows, int *scratch) {
    if (matrix == 0 || scratch == 0 || rows <= 0 || cols <= 0) {
        return;
    }
    if (left < 0) {
        left = 0;
    }
    if (right >= cols) {
        right = cols - 1;
    }
    if (left >= right) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }

    int mid = left + (right - left) / 2;
    int span = right - left + 1;

    for (int rb = 0; rb < rows; rb += block_rows) {
        int rend = rb + block_rows;
        if (rend > rows) {
            rend = rows;
        }

        for (int r = rb; r < rend; ++r) {
            int base = r * cols;

            for (int c = left; c <= mid; ++c) {
                scratch[c - left] = matrix[base + c];
            }
            for (int c = mid + 1, rev = right; c <= right; ++c, --rev) {
                scratch[c - left] = matrix[base + rev];
            }

            int i = 0;
            int j = span - 1;
            for (int c = left; c <= right; ++c) {
                int a = scratch[i];
                int b = scratch[j];
                if (a <= b) {
                    matrix[base + c] = a;
                    ++i;
                } else {
                    matrix[base + c] = b;
                    --j;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_column_band_in_rows(int *matrix, int rows, int cols, int left, int right, int block_rows, int *scratch)
{
    if (matrix == 0 || scratch == 0 || rows <= 0 || cols <= 0) {
        return;
    }
    if (left < 0) {
        left = 0;
    }
    if (right >= cols) {
        right = cols - 1;
    }
    if (left >= right) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }

    int mid = left + (right - left) / 2;
    int span = right - left + 1;
    int left_len = mid - left + 1;
    int right_len = span - left_len;
    const ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);

    for (int rb = 0; rb < rows; rb += block_rows) {
        int rend = rb + block_rows;
        if (rend > rows) {
            rend = rows;
        }

        for (int r = rb; r < rend; ++r) {
            int base = r * cols;

            int off = 0;
            while (off < left_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(left_len - off));
                vint32m1_t v = __riscv_vle32_v_i32m1(matrix + base + left + off, vl);
                __riscv_vse32_v_i32m1(scratch + off, v, vl);
                off += (int)vl;
            }

            off = 0;
            while (off < right_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(right_len - off));
                const int *src = matrix + base + right - off;
                vint32m1_t v = __riscv_vlse32_v_i32m1(src, neg_stride, vl);
                __riscv_vse32_v_i32m1(scratch + left_len + off, v, vl);
                off += (int)vl;
            }

            int i = 0;
            int j = span - 1;
            int c = left;

            while (c <= right) {
                int remaining = right - c + 1;
                int cur_left_remaining = left_len - i;

                if (cur_left_remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)cur_left_remaining);
                    int ivl = (int)vl;
                    if (ivl <= remaining && scratch[i + ivl - 1] <= scratch[j]) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(scratch + i, vl);
                        __riscv_vse32_v_i32m1(matrix + base + c, v, vl);
                        i += ivl;
                        c += ivl;
                        continue;
                    }
                }

                int a = scratch[i];
                int b = scratch[j];
                if (a <= b) {
                    matrix[base + c] = a;
                    ++i;
                } else {
                    matrix[base + c] = b;
                    --j;
                }
                ++c;
            }
        }
    }
}
