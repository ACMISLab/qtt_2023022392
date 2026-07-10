/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6635
 * Dataset record id: teacher::codenet_0cfe8809d3b8560c_variant_b::grounded_direct_v1
 * sample_id: codenet_0cfe8809d3b8560c_variant_b
 * split: val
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
void trimmed_mean_filter3x3(const int *src, int *dst, int rows, int cols, int stride) {
    int r, c, dr, dc, i, j;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[r * stride + c] = src[r * stride + c];
            } else {
                int window[9];
                int idx = 0;
                int sum = 0;

                for (dr = -1; dr <= 1; ++dr) {
                    for (dc = -1; dc <= 1; ++dc) {
                        int v = src[(r + dr) * stride + (c + dc)];
                        window[idx++] = v;
                        sum += v;
                    }
                }

                for (i = 0; i < 8; ++i) {
                    for (j = 0; j < 8 - i; ++j) {
                        if (window[j] > window[j + 1]) {
                            int tmp = window[j];
                            window[j] = window[j + 1];
                            window[j + 1] = tmp;
                        }
                    }
                }

                dst[r * stride + c] = (sum - window[0] - window[8]) / 7;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void trimmed_mean_filter3x3(const int *src, int *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int c = 0; c < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1(src + c, vl);
        __riscv_vse32_v_i32m1(dst + c, v, vl);
        c += (int)vl;
    }

    if (rows > 1) {
        int base = (rows - 1) * stride;
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + base + c, vl);
            __riscv_vse32_v_i32m1(dst + base + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_off = r * stride;
        dst[row_off] = src[row_off];
        dst[row_off + (cols - 1)] = src[row_off + (cols - 1)];

        int c = 1;
        while (c < cols - 1) {
            size_t avl = (size_t)(cols - c - 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            const int *s0 = src + (r - 1) * stride + c;
            const int *s1 = src + r * stride + c;
            const int *s2 = src + (r + 1) * stride + c;

            vint32m1_t a0 = __riscv_vle32_v_i32m1(s0 - 1, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(s0, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(s0 + 1, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(s1 - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(s1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(s1 + 1, vl);
            vint32m1_t c0 = __riscv_vle32_v_i32m1(s2 - 1, vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(s2, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(s2 + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c2, vl);

            vint32m1_t mn = __riscv_vmin_vv_i32m1(a0, a1, vl);
            mn = __riscv_vmin_vv_i32m1(mn, a2, vl);
            mn = __riscv_vmin_vv_i32m1(mn, b0, vl);
            mn = __riscv_vmin_vv_i32m1(mn, b1, vl);
            mn = __riscv_vmin_vv_i32m1(mn, b2, vl);
            mn = __riscv_vmin_vv_i32m1(mn, c0, vl);
            mn = __riscv_vmin_vv_i32m1(mn, c1, vl);
            mn = __riscv_vmin_vv_i32m1(mn, c2, vl);

            vint32m1_t mx = __riscv_vmax_vv_i32m1(a0, a1, vl);
            mx = __riscv_vmax_vv_i32m1(mx, a2, vl);
            mx = __riscv_vmax_vv_i32m1(mx, b0, vl);
            mx = __riscv_vmax_vv_i32m1(mx, b1, vl);
            mx = __riscv_vmax_vv_i32m1(mx, b2, vl);
            mx = __riscv_vmax_vv_i32m1(mx, c0, vl);
            mx = __riscv_vmax_vv_i32m1(mx, c1, vl);
            mx = __riscv_vmax_vv_i32m1(mx, c2, vl);

            vint32m1_t num = __riscv_vsub_vv_i32m1(sum, mn, vl);
            num = __riscv_vsub_vv_i32m1(num, mx, vl);
            vint32m1_t out = __riscv_vdiv_vx_i32m1(num, 7, vl);

            __riscv_vse32_v_i32m1(dst + row_off + c, out, vl);
            c += (int)vl;
        }
    }
}
