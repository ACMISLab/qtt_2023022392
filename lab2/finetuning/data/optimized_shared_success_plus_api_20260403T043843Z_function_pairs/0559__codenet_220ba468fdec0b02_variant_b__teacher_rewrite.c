/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0559
 * Dataset record id: teacher::codenet_220ba468fdec0b02_variant_b::grounded_direct_v1
 * sample_id: codenet_220ba468fdec0b02_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void neighborhood_sum3x3_blocked(const float *input, float *output, int rows, int cols, int stride) {
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r * stride + c] = 0.0f;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int rb = 1; rb < rows - 1; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int r = rb; r < r_end; ++r) {
            const float *top = input + (r - 1) * stride;
            const float *mid = input + r * stride;
            const float *bot = input + (r + 1) * stride;
            float *dst = output + r * stride;

            float window = top[0] + top[1] + top[2]
                         + mid[0] + mid[1] + mid[2]
                         + bot[0] + bot[1] + bot[2];
            dst[1] = window;

            for (int c = 2; c < cols - 1; ++c) {
                window += top[c + 1] + mid[c + 1] + bot[c + 1]
                        - top[c - 2] - mid[c - 2] - bot[c - 2];
                dst[c] = window;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_sum3x3_blocked(const float *input, float *output, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r * stride + c] = 0.0f;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    ptrdiff_t row_stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    for (int rb = 1; rb < rows - 1; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int r0 = rb; r0 < r_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r_end - r0));

            const float *top = input + (r0 - 1) * stride;
            const float *mid = input + r0 * stride;
            const float *bot = input + (r0 + 1) * stride;
            float *dst = output + r0 * stride;

            vfloat32m1_t window = __riscv_vlse32_v_f32m1(top + 0, row_stride_bytes, vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(top + 1, row_stride_bytes, vl), vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(top + 2, row_stride_bytes, vl), vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(mid + 0, row_stride_bytes, vl), vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(mid + 1, row_stride_bytes, vl), vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(mid + 2, row_stride_bytes, vl), vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(bot + 0, row_stride_bytes, vl), vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(bot + 1, row_stride_bytes, vl), vl);
            window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(bot + 2, row_stride_bytes, vl), vl);

            __riscv_vsse32_v_f32m1(dst + 1, row_stride_bytes, window, vl);

            for (int c = 2; c < cols - 1; ++c) {
                window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(top + (c + 1), row_stride_bytes, vl), vl);
                window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(mid + (c + 1), row_stride_bytes, vl), vl);
                window = __riscv_vfadd_vv_f32m1(window, __riscv_vlse32_v_f32m1(bot + (c + 1), row_stride_bytes, vl), vl);

                window = __riscv_vfsub_vv_f32m1(window, __riscv_vlse32_v_f32m1(top + (c - 2), row_stride_bytes, vl), vl);
                window = __riscv_vfsub_vv_f32m1(window, __riscv_vlse32_v_f32m1(mid + (c - 2), row_stride_bytes, vl), vl);
                window = __riscv_vfsub_vv_f32m1(window, __riscv_vlse32_v_f32m1(bot + (c - 2), row_stride_bytes, vl), vl);

                __riscv_vsse32_v_f32m1(dst + c, row_stride_bytes, window, vl);
            }

            r0 += (int)vl;
        }
    }
}
