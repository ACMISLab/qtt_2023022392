/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6882
 * Dataset record id: teacher::codenet_737d0bf49dbac2b4_variant_b::grounded_direct_v1
 * sample_id: codenet_737d0bf49dbac2b4_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void build_block_min_pyramid(const int *input, int rows, int cols, int levels, int *pyramid) {
    if (!input || !pyramid || rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    int plane = rows * cols;
    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            pyramid[row_off + c] = input[row_off + c];
        }
    }

    int prev_rows = rows;
    int prev_cols = cols;

    for (int lv = 1; lv < levels; ++lv) {
        int cur_rows = (prev_rows + 1) / 2;
        int cur_cols = (prev_cols + 1) / 2;
        int prev_base = (lv - 1) * plane;
        int cur_base = lv * plane;

        for (int r = 0; r < rows; ++r) {
            int out_row = cur_base + r * cols;
            for (int c = 0; c < cols; ++c) {
                pyramid[out_row + c] = 0;
            }
        }

        for (int r = 0; r < cur_rows; ++r) {
            int r0 = r * 2;
            int r1 = (r0 + 1 < prev_rows) ? (r0 + 1) : r0;
            int prev_row0 = prev_base + r0 * cols;
            int prev_row1 = prev_base + r1 * cols;
            int out_row = cur_base + r * cols;

            for (int c = 0; c < cur_cols; ++c) {
                int c0 = c * 2;
                int c1 = (c0 + 1 < prev_cols) ? (c0 + 1) : c0;

                int v00 = pyramid[prev_row0 + c0];
                int v01 = pyramid[prev_row0 + c1];
                int v10 = pyramid[prev_row1 + c0];
                int v11 = pyramid[prev_row1 + c1];

                int m0 = (v00 < v01) ? v00 : v01;
                int m1 = (v10 < v11) ? v10 : v11;
                pyramid[out_row + c] = (m0 < m1) ? m0 : m1;
            }
        }

        prev_rows = cur_rows;
        prev_cols = cur_cols;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_block_min_pyramid(const int *input, int rows, int cols, int levels, int *pyramid)
{
    if (!input || !pyramid || rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    int plane = rows * cols;

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        const int *src = input + row_off;
        int *dst = pyramid + row_off;
        int remaining = cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)src, vl);
            __riscv_vse32_v_i32m1((int32_t *)dst, v, vl);
            src += (int)vl;
            dst += (int)vl;
            remaining -= (int)vl;
        }
    }

    int prev_rows = rows;
    int prev_cols = cols;

    for (int lv = 1; lv < levels; ++lv) {
        int cur_rows = (prev_rows + 1) / 2;
        int cur_cols = (prev_cols + 1) / 2;
        int prev_base = (lv - 1) * plane;
        int cur_base = lv * plane;

        int *cur_plane = pyramid + cur_base;
        int to_zero = plane;
        vint32m1_t vzero;
        while (to_zero > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)to_zero);
            vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)cur_plane, vzero, vl);
            cur_plane += (int)vl;
            to_zero -= (int)vl;
        }

        for (int r = 0; r < cur_rows; ++r) {
            int r0 = r * 2;
            int r1 = (r0 + 1 < prev_rows) ? (r0 + 1) : r0;
            int prev_row0 = prev_base + r0 * cols;
            int prev_row1 = prev_base + r1 * cols;
            int out_row = cur_base + r * cols;

            int pairs = prev_cols >> 1;
            ptrdiff_t cstride2 = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

            int c = 0;
            while (c < pairs) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - c));
                const int *row0 = pyramid + prev_row0 + (c << 1);
                const int *row1 = pyramid + prev_row1 + (c << 1);

                vint32m1_t v00 = __riscv_vlse32_v_i32m1((const int32_t *)row0, cstride2, vl);
                vint32m1_t v01 = __riscv_vlse32_v_i32m1((const int32_t *)(row0 + 1), cstride2, vl);
                vint32m1_t v10 = __riscv_vlse32_v_i32m1((const int32_t *)row1, cstride2, vl);
                vint32m1_t v11 = __riscv_vlse32_v_i32m1((const int32_t *)(row1 + 1), cstride2, vl);

                vint32m1_t m0 = __riscv_vmin_vv_i32m1(v00, v01, vl);
                vint32m1_t m1 = __riscv_vmin_vv_i32m1(v10, v11, vl);
                vint32m1_t outv = __riscv_vmin_vv_i32m1(m0, m1, vl);

                __riscv_vse32_v_i32m1((int32_t *)(pyramid + out_row + c), outv, vl);
                c += (int)vl;
            }

            if (prev_cols & 1) {
                int last = prev_cols - 1;
                int v0 = pyramid[prev_row0 + last];
                int v1 = pyramid[prev_row1 + last];
                pyramid[out_row + (cur_cols - 1)] = (v0 < v1) ? v0 : v1;
            }
        }

        prev_rows = cur_rows;
        prev_cols = cur_cols;
    }
}
