/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4788
 * Dataset record id: teacher::codenet_ba7915e6c261c611_variant_b::grounded_direct_v1
 * sample_id: codenet_ba7915e6c261c611_variant_b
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
void prime_gated_neighborhood_sum(const float *input, int rows, int cols, float *output, unsigned char *row_mask, unsigned char *col_mask)
{
    if (!input || !output || !row_mask || !col_mask || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        row_mask[i] = 1;
    }
    for (int j = 0; j < cols; ++j) {
        col_mask[j] = 1;
    }

    if (rows > 0) row_mask[0] = 0;
    if (rows > 1) row_mask[1] = 0;
    if (cols > 0) col_mask[0] = 0;
    if (cols > 1) col_mask[1] = 0;

    for (int p = 2; p * p < rows; ++p) {
        if (!row_mask[p]) continue;
        for (int r = p * p; r < rows; r += p) {
            row_mask[r] = 0;
        }
    }

    for (int p = 2; p * p < cols; ++p) {
        if (!col_mask[p]) continue;
        for (int c = p * p; c < cols; c += p) {
            col_mask[c] = 0;
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            output[i * cols + j] = 0.0f;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        if (!row_mask[i]) continue;
        for (int j = 1; j < cols - 1; ++j) {
            if (!col_mask[j]) continue;
            float sum = 0.0f;
            for (int di = -1; di <= 1; ++di) {
                const float *row_ptr = input + (i + di) * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    sum += row_ptr[j + dj];
                }
            }
            output[i * cols + j] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_gated_neighborhood_sum(const float *input, int rows, int cols, float *output, unsigned char *row_mask, unsigned char *col_mask)
{
    if (!input || !output || !row_mask || !col_mask || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        row_mask[i] = 1;
    }
    for (int j = 0; j < cols; ++j) {
        col_mask[j] = 1;
    }

    if (rows > 0) row_mask[0] = 0;
    if (rows > 1) row_mask[1] = 0;
    if (cols > 0) col_mask[0] = 0;
    if (cols > 1) col_mask[1] = 0;

    for (int p = 2; p * p < rows; ++p) {
        if (!row_mask[p]) continue;
        for (int r = p * p; r < rows; r += p) {
            row_mask[r] = 0;
        }
    }

    for (int p = 2; p * p < cols; ++p) {
        if (!col_mask[p]) continue;
        for (int c = p * p; c < cols; c += p) {
            col_mask[c] = 0;
        }
    }

    for (int i = 0; i < rows; ++i) {
        float *out_row = output + i * cols;
        for (int j = 0; j < cols; ++j) {
            out_row[j] = 0.0f;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    for (int i = 1; i < rows - 1; ++i) {
        if (!row_mask[i]) continue;

        const float *row_top = input + (i - 1) * cols;
        const float *row_mid = input + i * cols;
        const float *row_bot = input + (i + 1) * cols;
        float *out_row = output + i * cols;

        int j = 1;
        const int j_end = cols - 1;
        while (j < j_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

            vfloat32m1_t t0 = __riscv_vle32_v_f32m1(row_top + (j - 1), vl);
            vfloat32m1_t t1 = __riscv_vle32_v_f32m1(row_top + j, vl);
            vfloat32m1_t t2 = __riscv_vle32_v_f32m1(row_top + (j + 1), vl);
            vfloat32m1_t top_sum = __riscv_vfadd_vv_f32m1(t0, t1, vl);
            top_sum = __riscv_vfadd_vv_f32m1(top_sum, t2, vl);

            vfloat32m1_t m0 = __riscv_vle32_v_f32m1(row_mid + (j - 1), vl);
            vfloat32m1_t m1 = __riscv_vle32_v_f32m1(row_mid + j, vl);
            vfloat32m1_t m2 = __riscv_vle32_v_f32m1(row_mid + (j + 1), vl);
            vfloat32m1_t mid_sum = __riscv_vfadd_vv_f32m1(m0, m1, vl);
            mid_sum = __riscv_vfadd_vv_f32m1(mid_sum, m2, vl);

            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_bot + (j - 1), vl);
            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_bot + j, vl);
            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_bot + (j + 1), vl);
            vfloat32m1_t bot_sum = __riscv_vfadd_vv_f32m1(b0, b1, vl);
            bot_sum = __riscv_vfadd_vv_f32m1(bot_sum, b2, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(top_sum, mid_sum, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, bot_sum, vl);

            vuint8mf4_t vcm = __riscv_vle8_v_u8mf4(col_mask + j, vl);
            vbool32_t mcol = __riscv_vmsne_vx_u8mf4_b32(vcm, (uint8_t)0, vl);
            __riscv_vse32_v_f32m1_m(mcol, out_row + j, sum, vl);

            j += (int)vl;
        }
    }
}
