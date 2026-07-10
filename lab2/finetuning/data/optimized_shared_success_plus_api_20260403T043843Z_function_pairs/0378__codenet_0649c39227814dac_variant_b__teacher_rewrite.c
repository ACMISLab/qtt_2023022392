/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0378
 * Dataset record id: teacher::codenet_0649c39227814dac_variant_b::grounded_direct_v1
 * sample_id: codenet_0649c39227814dac_variant_b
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
void build_zero_density_map(const int *d, int rows, int cols, int radius, int *integral, int *density) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    int stride = cols + 1;

    for (int r = 0; r <= rows; ++r) {
        integral[r * stride] = 0;
    }
    for (int c = 1; c <= cols; ++c) {
        integral[c] = 0;
    }

    for (int r = 1; r <= rows; ++r) {
        int src_base = (r - 1) * cols;
        int cur_base = r * stride;
        int prev_base = (r - 1) * stride;
        for (int c = 1; c <= cols; ++c) {
            int flag = (d[src_base + (c - 1)] == 0) ? 1 : 0;
            integral[cur_base + c] =
                flag +
                integral[cur_base + (c - 1)] +
                integral[prev_base + c] -
                integral[prev_base + (c - 1)];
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

        int top_i = top;
        int bottom_i = bottom + 1;

        for (int c = 0; c < cols; ++c) {
            int left = c - radius;
            int right = c + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= cols) {
                right = cols - 1;
            }

            int left_i = left;
            int right_i = right + 1;

            density[r * cols + c] =
                integral[bottom_i * stride + right_i] -
                integral[top_i * stride + right_i] -
                integral[bottom_i * stride + left_i] +
                integral[top_i * stride + left_i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_zero_density_map(const int *d, int rows, int cols, int radius, int *integral, int *density)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    int stride = cols + 1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int r = 0; r <= rows; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)((rows + 1) - r));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(integral + r * stride, byte_stride, vzero, vl);
        r += (int)vl;
    }

    for (int c = 1; c <= cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)((cols + 1) - c));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(integral + c, vzero, vl);
        c += (int)vl;
    }

    for (int r = 1; r <= rows; ++r) {
        const int *src = d + (r - 1) * cols;
        int *cur_row = integral + r * stride;
        const int *prev_row = integral + (r - 1) * stride;

        int row_sum = 0;
        for (int c = 1; c <= cols; ++c) {
            row_sum += (src[c - 1] == 0) ? 1 : 0;
            cur_row[c] = prev_row[c] + row_sum;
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

        int top_i = top;
        int bottom_i = bottom + 1;
        const int *bot_row = integral + bottom_i * stride;
        const int *top_row = integral + top_i * stride;
        int *dst_row = density + r * cols;

        int c = 0;
        int left_end = radius;
        if (left_end > cols) {
            left_end = cols;
        }

        for (; c < left_end; ++c) {
            int left = c - radius;
            int right = c + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= cols) {
                right = cols - 1;
            }

            int left_i = left;
            int right_i = right + 1;

            dst_row[c] =
                bot_row[right_i] -
                top_row[right_i] -
                bot_row[left_i] +
                top_row[left_i];
        }

        int right_start = cols - radius;
        if (right_start < c) {
            right_start = c;
        }

        if (c < right_start) {
            const int *bot_left = bot_row + (c - radius);
            const int *top_left = top_row + (c - radius);
            const int *bot_right = bot_row + (c + radius + 1);
            const int *top_right = top_row + (c + radius + 1);
            int *dst = dst_row + c;

            while (c < right_start) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(right_start - c));
                vint32m1_t vbr = __riscv_vle32_v_i32m1(bot_right, vl);
                vint32m1_t vtr = __riscv_vle32_v_i32m1(top_right, vl);
                vint32m1_t vbl = __riscv_vle32_v_i32m1(bot_left, vl);
                vint32m1_t vtl = __riscv_vle32_v_i32m1(top_left, vl);

                vint32m1_t v = __riscv_vsub_vv_i32m1(vbr, vtr, vl);
                v = __riscv_vsub_vv_i32m1(v, vbl, vl);
                v = __riscv_vadd_vv_i32m1(v, vtl, vl);
                __riscv_vse32_v_i32m1(dst, v, vl);

                c += (int)vl;
                bot_right += vl;
                top_right += vl;
                bot_left += vl;
                top_left += vl;
                dst += vl;
            }
        }

        for (; c < cols; ++c) {
            int left = c - radius;
            int right = c + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= cols) {
                right = cols - 1;
            }

            int left_i = left;
            int right_i = right + 1;

            dst_row[c] =
                bot_row[right_i] -
                top_row[right_i] -
                bot_row[left_i] +
                top_row[left_i];
        }
    }
}
