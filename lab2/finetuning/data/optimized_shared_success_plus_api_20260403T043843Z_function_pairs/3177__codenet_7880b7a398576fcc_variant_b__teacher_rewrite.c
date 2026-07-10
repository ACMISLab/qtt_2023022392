/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3177
 * Dataset record id: teacher::codenet_7880b7a398576fcc_variant_b::grounded_direct_v1
 * sample_id: codenet_7880b7a398576fcc_variant_b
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
void fold_mirror_neighborhood(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * stride;
        int up_base = (r > 0) ? (r - 1) * stride : row_base;
        int down_base = (r + 1 < rows) ? (r + 1) * stride : row_base;

        for (int left = 0, right = cols - 1; left <= right; ++left, --right) {
            int left_val = src[row_base + left];
            int right_val = src[row_base + right];
            int pair_sum = (left == right) ? left_val : (left_val + right_val);

            int v_context_left = src[up_base + left] + src[down_base + left];
            dst[row_base + left] = pair_sum + v_context_left;

            if (left != right) {
                int v_context_right = src[up_base + right] + src[down_base + right];
                dst[row_base + right] = pair_sum + v_context_right;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fold_mirror_neighborhood(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    ptrdiff_t row_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_col_byte_stride = -((ptrdiff_t)sizeof(int));
    int pair_count = cols / 2;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * stride;
        int up_base = (r > 0) ? (r - 1) * stride : row_base;
        int down_base = (r + 1 < rows) ? (r + 1) * stride : row_base;

        for (int i = 0; i < pair_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - i));

            const int *left_ptr = src + row_base + i;
            const int *right_ptr = src + row_base + (cols - 1 - i);

            vint32m1_t v_left = __riscv_vle32_v_i32m1(left_ptr, vl);
            vint32m1_t v_right = __riscv_vlse32_v_i32m1(right_ptr, neg_col_byte_stride, vl);
            vint32m1_t v_pair_sum = __riscv_vadd_vv_i32m1(v_left, v_right, vl);

            vint32m1_t v_up_left = __riscv_vle32_v_i32m1(src + up_base + i, vl);
            vint32m1_t v_down_left = __riscv_vle32_v_i32m1(src + down_base + i, vl);
            vint32m1_t v_ctx_left = __riscv_vadd_vv_i32m1(v_up_left, v_down_left, vl);
            vint32m1_t v_out_left = __riscv_vadd_vv_i32m1(v_pair_sum, v_ctx_left, vl);
            __riscv_vse32_v_i32m1(dst + row_base + i, v_out_left, vl);

            vint32m1_t v_up_right = __riscv_vlse32_v_i32m1(src + up_base + (cols - 1 - i), neg_col_byte_stride, vl);
            vint32m1_t v_down_right = __riscv_vlse32_v_i32m1(src + down_base + (cols - 1 - i), neg_col_byte_stride, vl);
            vint32m1_t v_ctx_right = __riscv_vadd_vv_i32m1(v_up_right, v_down_right, vl);
            vint32m1_t v_out_right = __riscv_vadd_vv_i32m1(v_pair_sum, v_ctx_right, vl);
            __riscv_vsse32_v_i32m1(dst + row_base + (cols - 1 - i), neg_col_byte_stride, v_out_right, vl);

            i += (int)vl;
        }

        if (cols & 1) {
            int c = cols / 2;
            int center_val = src[row_base + c];
            int v_context_center = src[up_base + c] + src[down_base + c];
            dst[row_base + c] = center_val + v_context_center;
        }

        (void)row_byte_stride;
    }
}
