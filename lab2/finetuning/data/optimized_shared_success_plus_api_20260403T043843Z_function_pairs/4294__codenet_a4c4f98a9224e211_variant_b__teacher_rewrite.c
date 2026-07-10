/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4294
 * Dataset record id: teacher::codenet_a4c4f98a9224e211_variant_b::grounded_direct_v1
 * sample_id: codenet_a4c4f98a9224e211_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int find_top2_block_sums(const float *matrix,
                         int rows,
                         int cols,
                         int block_h,
                         int block_w,
                         float *top1_sum,
                         float *top2_sum,
                         int *top1_r,
                         int *top1_c,
                         int *top2_r,
                         int *top2_c)
{
    if (!matrix || !top1_sum || !top2_sum || !top1_r || !top1_c || !top2_r || !top2_c) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int block_count = 0;
    float best1 = 0.0f;
    float best2 = 0.0f;
    int b1r = 0, b1c = 0, b2r = 0, b2c = 0;

    for (int r = 0; r <= rows - block_h; ++r) {
        for (int c = 0; c <= cols - block_w; ++c) {
            float sum = 0.0f;
            for (int br = 0; br < block_h; ++br) {
                const float *row_ptr = matrix + (r + br) * cols + c;
                for (int bc = 0; bc < block_w; ++bc) {
                    sum += row_ptr[bc];
                }
            }

            if (block_count == 0) {
                best1 = sum;
                best2 = sum;
                b1r = r;
                b1c = c;
                b2r = r;
                b2c = c;
            } else if (sum > best1) {
                best2 = best1;
                b2r = b1r;
                b2c = b1c;
                best1 = sum;
                b1r = r;
                b1c = c;
            } else if (sum > best2) {
                best2 = sum;
                b2r = r;
                b2c = c;
            }

            ++block_count;
        }
    }

    *top1_sum = best1;
    *top2_sum = best2;
    *top1_r = b1r;
    *top1_c = b1c;
    *top2_r = b2r;
    *top2_c = b2c;
    return block_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_top2_block_sums(const float *matrix, int rows, int cols, int block_h, int block_w, float *top1_sum, float *top2_sum, int *top1_r, int *top1_c, int *top2_r, int *top2_c)
{
    if (!matrix || !top1_sum || !top2_sum || !top1_r || !top1_c || !top2_r || !top2_c) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int block_count = 0;
    float best1 = 0.0f;
    float best2 = 0.0f;
    int b1r = 0, b1c = 0, b2r = 0, b2c = 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int r = 0; r <= rows - block_h; ++r) {
        for (int c = 0; c <= cols - block_w; ++c) {
            float sum = 0.0f;

            for (int br = 0; br < block_h; ++br) {
                const float *row_ptr = matrix + (r + br) * cols + c;
                vfloat32m1_t vacc = vzero;

                int bc = 0;
                while (bc < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - bc));
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + bc, vl);
                    vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, v, vl);
                    bc += (int)vl;
                }

                __riscv_vsetvl_e32m1(vlmax);
                vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                sum += __riscv_vfmv_f_s_f32m1_f32(red);
            }

            if (block_count == 0) {
                best1 = sum;
                best2 = sum;
                b1r = r;
                b1c = c;
                b2r = r;
                b2c = c;
            } else if (sum > best1) {
                best2 = best1;
                b2r = b1r;
                b2c = b1c;
                best1 = sum;
                b1r = r;
                b1c = c;
            } else if (sum > best2) {
                best2 = sum;
                b2r = r;
                b2c = c;
            }

            ++block_count;
        }
    }

    *top1_sum = best1;
    *top2_sum = best2;
    *top1_r = b1r;
    *top1_c = b1c;
    *top2_r = b2r;
    *top2_c = b2c;
    return block_count;
}
