/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5087
 * Dataset record id: teacher::codenet_c7b739d1089da211_variant_b::grounded_direct_v1
 * sample_id: codenet_c7b739d1089da211_variant_b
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
int median_filter_3x3_i32(const int *src, int *dst, int rows, int cols)
{
    int r, c, dr, dc, i;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;

            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
                continue;
            }

            int window[9];
            int k = 0;

            for (dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (dc = -1; dc <= 1; ++dc) {
                    window[k++] = src[base + (c + dc)];
                }
            }

            for (i = 1; i < 9; ++i) {
                int key = window[i];
                int j = i - 1;
                while (j >= 0 && window[j] > key) {
                    window[j + 1] = window[j];
                    --j;
                }
                window[j + 1] = key;
            }

            dst[idx] = window[4];
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int median_filter_3x3_i32(const int *src, int *dst, int rows, int cols)
{
    int r, c, dr, dc, i;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (src == dst) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                int idx = r * cols + c;

                if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                    dst[idx] = src[idx];
                    continue;
                }

                int window[9];
                int k = 0;

                for (dr = -1; dr <= 1; ++dr) {
                    int base = (r + dr) * cols;
                    for (dc = -1; dc <= 1; ++dc) {
                        window[k++] = src[base + (c + dc)];
                    }
                }

                for (i = 1; i < 9; ++i) {
                    int key = window[i];
                    int j = i - 1;
                    while (j >= 0 && window[j] > key) {
                        window[j + 1] = window[j];
                        --j;
                    }
                    window[j + 1] = key;
                }

                dst[idx] = window[4];
            }
        }
        return 0;
    }

    if (rows <= 2 || cols <= 2) {
        size_t total = (size_t)rows * (size_t)cols;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + idx, vl);
            __riscv_vse32_v_i32m1(dst + idx, v, vl);
            idx += vl;
        }
        return 0;
    }

    {
        int row_base = 0;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + row_base + c, vl);
            __riscv_vse32_v_i32m1(dst + row_base + c, v, vl);
            c += (int)vl;
        }
    }

    {
        int row_base = (rows - 1) * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + row_base + c, vl);
            __riscv_vse32_v_i32m1(dst + row_base + c, v, vl);
            c += (int)vl;
        }
    }

    for (r = 1; r < rows - 1; ++r) {
        const int *row_m1_base = src + (r - 1) * cols;
        const int *row_0_base = src + r * cols;
        const int *row_p1_base = src + (r + 1) * cols;
        int *dst_row = dst + r * cols;

        dst_row[0] = row_0_base[0];
        dst_row[cols - 1] = row_0_base[cols - 1];

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            const int *row_m1 = row_m1_base + c;
            const int *row_0 = row_0_base + c;
            const int *row_p1 = row_p1_base + c;

            vint32m1_t x0 = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
            vint32m1_t x1 = __riscv_vle32_v_i32m1(row_m1, vl);
            vint32m1_t x2 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
            vint32m1_t x3 = __riscv_vle32_v_i32m1(row_0 - 1, vl);
            vint32m1_t x4 = __riscv_vle32_v_i32m1(row_0, vl);
            vint32m1_t x5 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
            vint32m1_t x6 = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
            vint32m1_t x7 = __riscv_vle32_v_i32m1(row_p1, vl);
            vint32m1_t x8 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x1, x2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x1, x2, vl);
                x1 = mn;
                x2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x4, x5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x4, x5, vl);
                x4 = mn;
                x5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x7, x8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x7, x8, vl);
                x7 = mn;
                x8 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x0, x1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x0, x1, vl);
                x0 = mn;
                x1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x3, x4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x3, x4, vl);
                x3 = mn;
                x4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x6, x7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x6, x7, vl);
                x6 = mn;
                x7 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x1, x2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x1, x2, vl);
                x1 = mn;
                x2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x4, x5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x4, x5, vl);
                x4 = mn;
                x5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x7, x8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x7, x8, vl);
                x7 = mn;
                x8 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x0, x3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x0, x3, vl);
                x0 = mn;
                x3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x5, x8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x5, x8, vl);
                x5 = mn;
                x8 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x4, x7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x4, x7, vl);
                x4 = mn;
                x7 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x3, x6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x3, x6, vl);
                x3 = mn;
                x6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x1, x4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x1, x4, vl);
                x1 = mn;
                x4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x2, x5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x2, x5, vl);
                x2 = mn;
                x5 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x0, x3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x0, x3, vl);
                x0 = mn;
                x3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x5, x8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x5, x8, vl);
                x5 = mn;
                x8 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x4, x7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x4, x7, vl);
                x4 = mn;
                x7 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x0, x6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x0, x6, vl);
                x0 = mn;
                x6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x1, x7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x1, x7, vl);
                x1 = mn;
                x7 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x2, x8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x2, x8, vl);
                x2 = mn;
                x8 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x0, x1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x0, x1, vl);
                x0 = mn;
                x1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x2, x3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x2, x3, vl);
                x2 = mn;
                x3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x4, x5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x4, x5, vl);
                x4 = mn;
                x5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x6, x7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x6, x7, vl);
                x6 = mn;
                x7 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x1, x2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x1, x2, vl);
                x1 = mn;
                x2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x3, x4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x3, x4, vl);
                x3 = mn;
                x4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x5, x6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x5, x6, vl);
                x5 = mn;
                x6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x7, x8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x7, x8, vl);
                x7 = mn;
                x8 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x2, x3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x2, x3, vl);
                x2 = mn;
                x3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x4, x5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x4, x5, vl);
                x4 = mn;
                x5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x6, x7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x6, x7, vl);
                x6 = mn;
                x7 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x1, x2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x1, x2, vl);
                x1 = mn;
                x2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x3, x4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x3, x4, vl);
                x3 = mn;
                x4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x5, x6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x5, x6, vl);
                x5 = mn;
                x6 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x2, x3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x2, x3, vl);
                x2 = mn;
                x3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(x4, x5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(x4, x5, vl);
                x4 = mn;
                x5 = mx;
            }

            __riscv_vse32_v_i32m1(dst_row + c, x4, vl);
            c += (int)vl;
        }
    }

    return 0;
}
