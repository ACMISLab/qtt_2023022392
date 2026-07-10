/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6694
 * Dataset record id: teacher::codenet_28abfe421286668f_variant_b::grounded_direct_v1
 * sample_id: codenet_28abfe421286668f_variant_b
 * split: val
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
void neighborhood_box_sum(const int *grid, int rows, int cols, int radius, long *prefix, long *out) {
    if (!grid || !prefix || !out || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        long row_acc = 0;
        int base = r * cols;
        int up_base = (r - 1) * cols;
        for (int c = 0; c < cols; ++c) {
            row_acc += (long)grid[base + c];
            long up = (r > 0) ? prefix[up_base + c] : 0;
            prefix[base + c] = row_acc + up;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        int out_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            long total = prefix[r1 * cols + c1];
            long above = (r0 > 0) ? prefix[(r0 - 1) * cols + c1] : 0;
            long left = (c0 > 0) ? prefix[r1 * cols + (c0 - 1)] : 0;
            long corner = (r0 > 0 && c0 > 0) ? prefix[(r0 - 1) * cols + (c0 - 1)] : 0;

            out[out_base + c] = total - above - left + corner;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_box_sum(const int *grid, int rows, int cols, int radius, long *prefix, long *out)
{
    if (!grid || !prefix || !out || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        long row_acc = 0;
        int base = r * cols;
        int up_base = (r - 1) * cols;
        for (int c = 0; c < cols; ++c) {
            row_acc += (long)grid[base + c];
            long up = (r > 0) ? prefix[up_base + c] : 0;
            prefix[base + c] = row_acc + up;
        }
    }

    int vec_start = radius + 1;
    int vec_end = cols - radius;
    if (vec_start < 0) vec_start = 0;
    if (vec_end < 0) vec_end = 0;
    if (vec_end > cols) vec_end = cols;
    if (vec_start > cols) vec_start = cols;
    if (vec_start > vec_end) vec_start = vec_end;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        int out_base = r * cols;
        int row1_base = r1 * cols;
        int row0m1_base = (r0 - 1) * cols;

        int c = 0;
        for (; c < vec_start; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            long total = prefix[row1_base + c1];
            long above = (r0 > 0) ? prefix[row0m1_base + c1] : 0;
            long left = (c0 > 0) ? prefix[row1_base + (c0 - 1)] : 0;
            long corner = (r0 > 0 && c0 > 0) ? prefix[row0m1_base + (c0 - 1)] : 0;

            out[out_base + c] = total - above - left + corner;
        }

        if (c < vec_end) {
            if (r0 > 0) {
                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(vec_end - c));
                    int c1 = c + radius;
                    int left_idx = c - radius - 1;

                    vint64m1_t v_total = __riscv_vle64_v_i64m1((const int64_t *)(prefix + row1_base + c1), vl);
                    vint64m1_t v_above = __riscv_vle64_v_i64m1((const int64_t *)(prefix + row0m1_base + c1), vl);
                    vint64m1_t v_left = __riscv_vle64_v_i64m1((const int64_t *)(prefix + row1_base + left_idx), vl);
                    vint64m1_t v_corner = __riscv_vle64_v_i64m1((const int64_t *)(prefix + row0m1_base + left_idx), vl);

                    vint64m1_t v_sum = __riscv_vsub_vv_i64m1(v_total, v_above, vl);
                    v_sum = __riscv_vsub_vv_i64m1(v_sum, v_left, vl);
                    v_sum = __riscv_vadd_vv_i64m1(v_sum, v_corner, vl);

                    __riscv_vse64_v_i64m1((int64_t *)(out + out_base + c), v_sum, vl);
                    c += (int)vl;
                }
            } else {
                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(vec_end - c));
                    int c1 = c + radius;
                    int left_idx = c - radius - 1;

                    vint64m1_t v_total = __riscv_vle64_v_i64m1((const int64_t *)(prefix + row1_base + c1), vl);
                    vint64m1_t v_left = __riscv_vle64_v_i64m1((const int64_t *)(prefix + row1_base + left_idx), vl);
                    vint64m1_t v_sum = __riscv_vsub_vv_i64m1(v_total, v_left, vl);

                    __riscv_vse64_v_i64m1((int64_t *)(out + out_base + c), v_sum, vl);
                    c += (int)vl;
                }
            }
        }

        for (; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            long total = prefix[row1_base + c1];
            long above = (r0 > 0) ? prefix[row0m1_base + c1] : 0;
            long left = (c0 > 0) ? prefix[row1_base + (c0 - 1)] : 0;
            long corner = (r0 > 0 && c0 > 0) ? prefix[row0m1_base + (c0 - 1)] : 0;

            out[out_base + c] = total - above - left + corner;
        }
    }
}
