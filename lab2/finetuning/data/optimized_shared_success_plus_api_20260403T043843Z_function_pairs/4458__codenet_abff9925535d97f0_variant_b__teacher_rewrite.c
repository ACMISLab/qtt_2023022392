/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4458
 * Dataset record id: teacher::codenet_abff9925535d97f0_variant_b::grounded_direct_v1
 * sample_id: codenet_abff9925535d97f0_variant_b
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
int blockwise_min_accumulate(const int *matrix, int rows, int cols, int block_h, int block_w, int *block_min, int block_stride)
{
    int br, bc, r, c;
    int sum = 0;

    if (!matrix || !block_min || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_stride <= 0)
    {
        return 0;
    }

    for (br = 0; br < rows; br += block_h)
    {
        int out_r = br / block_h;
        int r_end = br + block_h;
        if (r_end > rows)
        {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_w)
        {
            int out_c = bc / block_w;
            int c_end = bc + block_w;
            int min_val = matrix[br * cols + bc];

            if (c_end > cols)
            {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r)
            {
                int row_base = r * cols;
                for (c = bc; c < c_end; ++c)
                {
                    int v = matrix[row_base + c];
                    if (v < min_val)
                    {
                        min_val = v;
                    }
                }
            }

            block_min[out_r * block_stride + out_c] = min_val;
            sum += min_val;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_min_accumulate(const int *matrix, int rows, int cols, int block_h, int block_w, int *block_min, int block_stride)
{
    int br, bc, r;
    int sum = 0;

    if (!matrix || !block_min || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_stride <= 0)
    {
        return 0;
    }

    for (br = 0; br < rows; br += block_h)
    {
        int out_r = br / block_h;
        int r_end = br + block_h;
        if (r_end > rows)
        {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_w)
        {
            int out_c = bc / block_w;
            int c_end = bc + block_w;
            int min_val = matrix[br * cols + bc];

            if (c_end > cols)
            {
                c_end = cols;
            }

            int width = c_end - bc;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vmin = __riscv_vmv_v_x_i32m1(min_val, vlmax);

            for (r = br; r < r_end; ++r)
            {
                const int *p = matrix + r * cols + bc;
                int remaining = width;
                while (remaining > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                    vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
                    p += vl;
                    remaining -= (int)vl;
                }
            }

            vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(
                vmin, __riscv_vmv_v_x_i32m1(min_val, vlmax), vlmax);
            min_val = __riscv_vmv_x_s_i32m1_i32(vred);

            block_min[out_r * block_stride + out_c] = min_val;
            sum += min_val;
        }
    }

    return sum;
}
