/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1645
 * Dataset record id: teacher::codenet_3aaac799ded36ae7_variant_b::grounded_direct_v1
 * sample_id: codenet_3aaac799ded36ae7_variant_b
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
void accumulate_local_windows(const int *matrix, int *window_sum, int rows, int cols, int stride, int radius, long long *scratch) {
    if (matrix == 0 || window_sum == 0 || scratch == 0) {
        return;
    }
    if (rows <= 0 || cols <= 0 || stride < cols || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = matrix + r * stride;
        long long *pref_row = scratch + r * stride;
        long long row_acc = 0;
        for (int c = 0; c < cols; ++c) {
            row_acc += (long long)src_row[c];
            pref_row[c] = row_acc;
            if (r > 0) {
                pref_row[c] += scratch[(r - 1) * stride + c];
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int top = r - radius;
        int bottom = r + radius;
        if (top < 0) {
            top = 0;
        }
        if (bottom >= rows) {
            bottom = rows - 1;
        }

        for (int c = 0; c < cols; ++c) {
            int left = c - radius;
            int right = c + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= cols) {
                right = cols - 1;
            }

            long long sum = scratch[bottom * stride + right];
            if (top > 0) {
                sum -= scratch[(top - 1) * stride + right];
            }
            if (left > 0) {
                sum -= scratch[bottom * stride + (left - 1)];
            }
            if (top > 0 && left > 0) {
                sum += scratch[(top - 1) * stride + (left - 1)];
            }

            window_sum[r * stride + c] = (int)sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_local_windows(const int *matrix, int *window_sum, int rows, int cols, int stride, int radius, long long *scratch)
{
    if (matrix == 0 || window_sum == 0 || scratch == 0) {
        return;
    }
    if (rows <= 0 || cols <= 0 || stride < cols || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = matrix + r * stride;
        long long *pref_row = scratch + r * stride;

        long long row_acc = 0;
        for (int c = 0; c < cols; ++c) {
            row_acc += (long long)src_row[c];
            pref_row[c] = row_acc;
        }

        if (r > 0) {
            const int64_t *prev64 = (const int64_t *)(scratch + (r - 1) * stride);
            int64_t *cur64 = (int64_t *)pref_row;
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint64m1_t vcur = __riscv_vle64_v_i64m1(cur64 + c, vl);
                vint64m1_t vprev = __riscv_vle64_v_i64m1(prev64 + c, vl);
                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vcur, vprev, vl);
                __riscv_vse64_v_i64m1(cur64 + c, vsum, vl);
                c += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int top = r - radius;
        int bottom = r + radius;
        if (top < 0) top = 0;
        if (bottom >= rows) bottom = rows - 1;

        const int64_t *bottom64 = (const int64_t *)(scratch + bottom * stride);
        const int top_has = (top > 0);
        const int64_t *topm1_64 = top_has ? (const int64_t *)(scratch + (top - 1) * stride) : (const int64_t *)0;

        int c_start = radius + 1;
        int c_end_excl = cols - radius;

        if (c_start < 0) c_start = 0;
        if (c_end_excl < 0) c_end_excl = 0;
        if (c_start > cols) c_start = cols;
        if (c_end_excl > cols) c_end_excl = cols;

        for (int c = 0; c < c_start && c < cols; ++c) {
            int left = c - radius;
            int right = c + radius;
            if (left < 0) left = 0;
            if (right >= cols) right = cols - 1;

            long long sum = scratch[bottom * stride + right];
            if (top > 0) {
                sum -= scratch[(top - 1) * stride + right];
            }
            if (left > 0) {
                sum -= scratch[bottom * stride + (left - 1)];
            }
            if (top > 0 && left > 0) {
                sum += scratch[(top - 1) * stride + (left - 1)];
            }
            window_sum[r * stride + c] = (int)sum;
        }

        if (c_start < c_end_excl) {
            for (int c = c_start; c < c_end_excl; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end_excl - c));

                const ptrdiff_t ll_byte_stride = (ptrdiff_t)sizeof(long long);
                const int32_t *br_ptr = (const int32_t *)(bottom64 + (c + radius));
                const int32_t *bl_ptr = (const int32_t *)(bottom64 + (c - radius - 1));

                vint32m1_t vbr = __riscv_vlse32_v_i32m1(br_ptr, ll_byte_stride, vl);
                vint32m1_t vbl = __riscv_vlse32_v_i32m1(bl_ptr, ll_byte_stride, vl);
                vint32m1_t vsum = __riscv_vsub_vv_i32m1(vbr, vbl, vl);

                if (top_has) {
                    const int32_t *tr_ptr = (const int32_t *)(topm1_64 + (c + radius));
                    const int32_t *tl_ptr = (const int32_t *)(topm1_64 + (c - radius - 1));
                    vint32m1_t vtr = __riscv_vlse32_v_i32m1(tr_ptr, ll_byte_stride, vl);
                    vint32m1_t vtl = __riscv_vlse32_v_i32m1(tl_ptr, ll_byte_stride, vl);
                    vsum = __riscv_vsub_vv_i32m1(vsum, vtr, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vtl, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(window_sum + r * stride + c), vsum, vl);

                c += (int)vl;
            }
        }

        for (int c = c_end_excl; c < cols; ++c) {
            int left = c - radius;
            int right = c + radius;
            if (left < 0) left = 0;
            if (right >= cols) right = cols - 1;

            long long sum = scratch[bottom * stride + right];
            if (top > 0) {
                sum -= scratch[(top - 1) * stride + right];
            }
            if (left > 0) {
                sum -= scratch[bottom * stride + (left - 1)];
            }
            if (top > 0 && left > 0) {
                sum += scratch[(top - 1) * stride + (left - 1)];
            }
            window_sum[r * stride + c] = (int)sum;
        }
    }
}
