/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3417
 * Dataset record id: teacher::codenet_8190ed4aa42cbc75_variant_b::grounded_direct_v1
 * sample_id: codenet_8190ed4aa42cbc75_variant_b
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
int layered_matrix_area_score(const int *matrix, int rows, int cols, int stride, int step)
{
    int top = 0;
    int left = 0;
    int bottom = rows;
    int right = cols;
    int score = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || step <= 0) {
        return 0;
    }

    while (bottom - top > 0 && right - left > 0) {
        int h = bottom - top;
        int w = right - left;
        int border_sum = 0;
        int r = top;

        while (r < bottom) {
            int c = left;
            while (c < right) {
                if (r == top || r == bottom - 1 || c == left || c == right - 1) {
                    border_sum += matrix[r * stride + c];
                }
                c++;
            }
            r++;
        }

        score += (h - w) * (h - w) * border_sum;

        top += step;
        left += step;
        bottom -= step;
        right -= step;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int layered_matrix_area_score(const int *matrix, int rows, int cols, int stride, int step)
{
    int top = 0;
    int left = 0;
    int bottom = rows;
    int right = cols;
    int score = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || step <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (bottom - top > 0 && right - left > 0) {
        int h = bottom - top;
        int w = right - left;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        vint32m1_t vacc = vzero;

        if (h == 1) {
            const int *row_ptr = matrix + top * stride + left;
            int c = 0;
            while (c < w) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                c += (int)vl;
            }
        } else if (w == 1) {
            const int *col_ptr = matrix + top * stride + left;
            int r = 0;
            while (r < h) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(h - r));
                vint32m1_t v = __riscv_vlse32_v_i32m1(col_ptr + r * stride, byte_stride, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                r += (int)vl;
            }
        } else {
            const int *top_ptr = matrix + top * stride + left;
            int c_top = 0;
            while (c_top < w) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c_top));
                vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr + c_top, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vtop, vl);
                c_top += (int)vl;
            }

            int mid_rows = h - 2;
            if (mid_rows > 0) {
                const int *left_col_ptr = matrix + (top + 1) * stride + left;
                const int *right_col_ptr = matrix + (top + 1) * stride + (right - 1);
                int r = 0;
                while (r < mid_rows) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_rows - r));
                    vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_col_ptr + r * stride, byte_stride, vl);
                    vint32m1_t vright = __riscv_vlse32_v_i32m1(right_col_ptr + r * stride, byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);
                    r += (int)vl;
                }
            }

            const int *bottom_ptr = matrix + (bottom - 1) * stride + left;
            int c_bot = 0;
            while (c_bot < w) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c_bot));
                vint32m1_t vbot = __riscv_vle32_v_i32m1(bottom_ptr + c_bot, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vbot, vl);
                c_bot += (int)vl;
            }
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int border_sum = __riscv_vmv_x_s_i32m1_i32(vred);

        int d = h - w;
        score += d * d * border_sum;

        top += step;
        left += step;
        bottom -= step;
        right -= step;
    }

    return score;
}
