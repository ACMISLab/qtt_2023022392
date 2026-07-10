/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3276
 * Dataset record id: teacher::codenet_7c0d2fb84dd56170_variant_b::grounded_direct_v1
 * sample_id: codenet_7c0d2fb84dd56170_variant_b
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
int collect_dense_blocks_reverse(const float *matrix, int rows, int cols,
                                 int block_h, int block_w, float threshold,
                                 float *selected_sums) {
    if (!matrix || !selected_sums || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    int total_blocks = block_rows * block_cols;
    int write_pos = total_blocks;

    for (int br = block_rows - 1; br >= 0; --br) {
        for (int bc = block_cols - 1; bc >= 0; --bc) {
            float sum = 0.0f;
            int r0 = br * block_h;
            int c0 = bc * block_w;

            for (int r = 0; r < block_h; ++r) {
                const float *row_ptr = matrix + (r0 + r) * cols + c0;
                for (int c = 0; c < block_w; ++c) {
                    sum += row_ptr[c];
                }
            }

            if (sum >= threshold) {
                --write_pos;
                selected_sums[write_pos] = sum;
            }
        }
    }

    int kept = total_blocks - write_pos;
    for (int i = 0; i < kept; ++i) {
        selected_sums[i] = selected_sums[write_pos + i];
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_dense_blocks_reverse(const float *matrix,
                                 int rows,
                                 int cols,
                                 int block_h,
                                 int block_w,
                                 float threshold,
                                 float *selected_sums)
{
    if (!matrix || !selected_sums || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    int total_blocks = block_rows * block_cols;
    int write_pos = total_blocks;

    for (int br = block_rows - 1; br >= 0; --br) {
        for (int bc = block_cols - 1; bc >= 0; --bc) {
            int r0 = br * block_h;
            int c0 = bc * block_w;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            for (int r = 0; r < block_h; ++r) {
                const float *row_ptr = matrix + (r0 + r) * cols + c0;
                int c = 0;
                while (c < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + c, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                    c += (int)vl;
                }
            }

            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vinit, vlmax);
            float sum = 0.0f;
            __riscv_vse32_v_f32m1(&sum, vred, 1);

            if (sum >= threshold) {
                --write_pos;
                selected_sums[write_pos] = sum;
            }
        }
    }

    int kept = total_blocks - write_pos;
    for (int i = 0; i < kept;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(kept - i));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(selected_sums + write_pos + i, vl);
        __riscv_vse32_v_f32m1(selected_sums + i, v, vl);
        i += (int)vl;
    }

    return kept;
}
