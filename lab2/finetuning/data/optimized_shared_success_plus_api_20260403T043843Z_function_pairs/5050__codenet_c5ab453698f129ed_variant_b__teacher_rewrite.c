/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5050
 * Dataset record id: teacher::codenet_c5ab453698f129ed_variant_b::grounded_direct_v1
 * sample_id: codenet_c5ab453698f129ed_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void matrix_box_filter_i32(const int *src, int *dst, int rows, int cols, int stride) {
    int r = 0;
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
            } else {
                int rr = r - 1;
                int sum = 0;
                while (rr <= r + 1) {
                    const int *p = src + rr * stride + (c - 1);
                    sum += p[0] + p[1] + p[2];
                    rr++;
                }
                dst[idx] = sum / 9;
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_box_filter_i32(const int *src, int *dst, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
    }
    if (rows == 1) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * stride;
        dst[row_base] = src[row_base];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *top = (const int32_t *)(src + (r - 1) * stride + c);
            const int32_t *mid = (const int32_t *)(src + r * stride + c);
            const int32_t *bot = (const int32_t *)(src + (r + 1) * stride + c);

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top - 1, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + 1, vl);
            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid - 1, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + 1, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            vint32m1_t out = __riscv_vdiv_vx_i32m1(sum, 9, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + row_base + c), out, vl);

            c += (int)vl;
        }

        dst[row_base + cols - 1] = src[row_base + cols - 1];
    }

    int last_base = (rows - 1) * stride;
    for (int c = 0; c < cols; ++c) {
        dst[last_base + c] = src[last_base + c];
    }
}
