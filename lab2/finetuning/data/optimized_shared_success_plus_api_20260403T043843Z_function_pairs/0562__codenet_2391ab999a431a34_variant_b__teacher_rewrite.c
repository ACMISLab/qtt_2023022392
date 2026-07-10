/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0562
 * Dataset record id: teacher::codenet_2391ab999a431a34_variant_b::grounded_direct_v1
 * sample_id: codenet_2391ab999a431a34_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int locate_cold_block(const float *grid, int rows, int cols, int block_h, int block_w, float pivot, int *out_row, int *out_col)
{
    if (!grid || !out_row || !out_col || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols)
        return -1;

    for (int r = rows - block_h; r >= 0; --r)
    {
        for (int c = cols - block_w; c >= 0; --c)
        {
            float sum = 0.0f;
            for (int br = 0; br < block_h; ++br)
            {
                const float *row_ptr = grid + (r + br) * cols + c;
                for (int bc = 0; bc < block_w; ++bc)
                    sum += row_ptr[bc];
            }

            float avg = sum / (float)(block_h * block_w);
            if (avg < pivot)
            {
                *out_row = r;
                *out_col = c;
                return r * cols + c;
            }
        }
    }

    *out_row = -1;
    *out_col = -1;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_cold_block(const float *grid, int rows, int cols, int block_h, int block_w, float pivot, int *out_row, int *out_col)
{
    if (!grid || !out_row || !out_col || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols)
        return -1;

    for (int r = rows - block_h; r >= 0; --r)
    {
        for (int c = cols - block_w; c >= 0; --c)
        {
            float sum = 0.0f;
            for (int br = 0; br < block_h; ++br)
            {
                const float *row_ptr = grid + (r + br) * cols + c;
                int bc = 0;
                while (bc < block_w)
                {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(block_w - bc));
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + bc, vl);
                    vfloat32m1_t v_acc = __riscv_vfmv_v_f_f32m1(sum, vl);
                    v_acc = __riscv_vfredosum_vs_f32m1_f32m1(v, v_acc, vl);
                    sum = __riscv_vfmv_f_s_f32m1_f32(v_acc);
                    bc += (int)vl;
                }
            }

            float avg = sum / (float)(block_h * block_w);
            if (avg < pivot)
            {
                *out_row = r;
                *out_col = c;
                return r * cols + c;
            }
        }
    }

    *out_row = -1;
    *out_col = -1;
    return -1;
}
