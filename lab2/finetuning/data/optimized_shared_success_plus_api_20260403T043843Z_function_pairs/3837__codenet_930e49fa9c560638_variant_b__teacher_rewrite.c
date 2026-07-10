/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3837
 * Dataset record id: teacher::codenet_930e49fa9c560638_variant_b::grounded_direct_v1
 * sample_id: codenet_930e49fa9c560638_variant_b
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
void matrix_median3x3(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0)
    {
        return;
    }

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1)
            {
                dst[r * cols + c] = src[r * cols + c];
                continue;
            }

            int sorted[9];
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr)
            {
                const int *row_ptr = src + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc)
                {
                    int value = row_ptr[c + dc];
                    int pos = count;

                    while (pos > 0 && sorted[pos - 1] > value)
                    {
                        sorted[pos] = sorted[pos - 1];
                        --pos;
                    }

                    sorted[pos] = value;
                    ++count;
                }
            }

            dst[r * cols + c] = sorted[4];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_median3x3(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0)
    {
        return;
    }

    if (rows <= 2 || cols <= 2)
    {
        for (int r = 0; r < rows; ++r)
        {
            int c = 0;
            while (c < cols)
            {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + r * cols + c, vl);
                __riscv_vse32_v_i32m1(dst + r * cols + c, v, vl);
                c += (int)vl;
            }
        }
        return;
    }

    {
        int c = 0;
        while (c < cols)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vtop = __riscv_vle32_v_i32m1(src + c, vl);
            vint32m1_t vbot = __riscv_vle32_v_i32m1(src + (rows - 1) * cols + c, vl);
            __riscv_vse32_v_i32m1(dst + c, vtop, vl);
            __riscv_vse32_v_i32m1(dst + (rows - 1) * cols + c, vbot, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r)
    {
        dst[r * cols] = src[r * cols];
        dst[r * cols + (cols - 1)] = src[r * cols + (cols - 1)];

        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;
        int *dst_row = dst + r * cols;

        int c = 1;
        while (c < cols - 1)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v0 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
            vint32m1_t v3 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t v4 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t v5 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
            vint32m1_t v6 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t v7 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v8 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            for (int pass = 0; pass < 9; ++pass)
            {
                if ((pass & 1) == 0)
                {
                    vint32m1_t tmin01 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    vint32m1_t tmax01 = __riscv_vmax_vv_i32m1(v0, v1, vl);
                    v0 = tmin01;
                    v1 = tmax01;

                    vint32m1_t tmin23 = __riscv_vmin_vv_i32m1(v2, v3, vl);
                    vint32m1_t tmax23 = __riscv_vmax_vv_i32m1(v2, v3, vl);
                    v2 = tmin23;
                    v3 = tmax23;

                    vint32m1_t tmin45 = __riscv_vmin_vv_i32m1(v4, v5, vl);
                    vint32m1_t tmax45 = __riscv_vmax_vv_i32m1(v4, v5, vl);
                    v4 = tmin45;
                    v5 = tmax45;

                    vint32m1_t tmin67 = __riscv_vmin_vv_i32m1(v6, v7, vl);
                    vint32m1_t tmax67 = __riscv_vmax_vv_i32m1(v6, v7, vl);
                    v6 = tmin67;
                    v7 = tmax67;
                }
                else
                {
                    vint32m1_t tmin12 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    vint32m1_t tmax12 = __riscv_vmax_vv_i32m1(v1, v2, vl);
                    v1 = tmin12;
                    v2 = tmax12;

                    vint32m1_t tmin34 = __riscv_vmin_vv_i32m1(v3, v4, vl);
                    vint32m1_t tmax34 = __riscv_vmax_vv_i32m1(v3, v4, vl);
                    v3 = tmin34;
                    v4 = tmax34;

                    vint32m1_t tmin56 = __riscv_vmin_vv_i32m1(v5, v6, vl);
                    vint32m1_t tmax56 = __riscv_vmax_vv_i32m1(v5, v6, vl);
                    v5 = tmin56;
                    v6 = tmax56;

                    vint32m1_t tmin78 = __riscv_vmin_vv_i32m1(v7, v8, vl);
                    vint32m1_t tmax78 = __riscv_vmax_vv_i32m1(v7, v8, vl);
                    v7 = tmin78;
                    v8 = tmax78;
                }
            }

            __riscv_vse32_v_i32m1(dst_row + c, v4, vl);

            c += (int)vl;
        }
    }
}
