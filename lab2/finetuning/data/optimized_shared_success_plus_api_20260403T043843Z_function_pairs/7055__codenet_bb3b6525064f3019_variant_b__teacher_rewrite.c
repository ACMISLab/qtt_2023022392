/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7055
 * Dataset record id: teacher::codenet_bb3b6525064f3019_variant_b::grounded_direct_v1
 * sample_id: codenet_bb3b6525064f3019_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
void update_hierarchical_grid(int *pyramid, int capacity, int levels, int base_rows, int base_cols, int row, int col, int delta) {
    if (pyramid == 0 || capacity <= 0 || levels <= 0 || base_rows <= 0 || base_cols <= 0) {
        return;
    }

    int r = row;
    int c = col;
    int rows = base_rows;
    int cols = base_cols;
    int offset = 0;

    for (int lv = 0; lv < levels && rows > 0 && cols > 0; ++lv) {
        int plane = rows * cols;
        if (plane <= 0 || offset + plane > capacity) {
            return;
        }
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            return;
        }

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : c;

        for (int i = r0; i <= r1; ++i) {
            int base = offset + i * cols;
            for (int j = c0; j <= c1; ++j) {
                int add = (i == r && j == c) ? delta : delta / 4;
                pyramid[base + j] += add;
            }
        }

        if (rows == 1 && cols == 1) {
            break;
        }

        offset += plane;
        r >>= 1;
        c >>= 1;
        rows = (rows + 1) >> 1;
        cols = (cols + 1) >> 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_hierarchical_grid(int *pyramid, int capacity, int levels, int base_rows, int base_cols, int row, int col, int delta)
{
    if (pyramid == 0 || capacity <= 0 || levels <= 0 || base_rows <= 0 || base_cols <= 0) {
        return;
    }

    int r = row;
    int c = col;
    int rows = base_rows;
    int cols = base_cols;
    int offset = 0;

    for (int lv = 0; lv < levels && rows > 0 && cols > 0; ++lv) {
        int plane = rows * cols;
        if (plane <= 0 || offset + plane > capacity) {
            return;
        }
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            return;
        }

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : c;
        int span = c1 - c0 + 1;
        int quarter = delta / 4;

        for (int i = r0; i <= r1; ++i) {
            int row_base = offset + i * cols + c0;
            int done = 0;
            while (done < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - done));
                vint32m1_t v =
                    __riscv_vle32_v_i32m1(pyramid + row_base + done, vl);
                v = __riscv_vadd_vx_i32m1(v, quarter, vl);
                __riscv_vse32_v_i32m1(pyramid + row_base + done, v, vl);
                done += (int)vl;
            }

            if (i == r) {
                pyramid[offset + i * cols + c] += (delta - quarter);
            }
        }

        if (rows == 1 && cols == 1) {
            break;
        }

        offset += plane;
        r >>= 1;
        c >>= 1;
        rows = (rows + 1) >> 1;
        cols = (cols + 1) >> 1;
    }
}
