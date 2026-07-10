/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1196
 * Dataset record id: teacher::codenet_2aa3eb6f5b3d3920_variant_b::grounded_direct_v1
 * sample_id: codenet_2aa3eb6f5b3d3920_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int insert_column_with_neighborhood_sum(const float *input,
                                        int rows,
                                        int cols,
                                        int insert_col,
                                        const float *insert_values,
                                        float *output) {
    if (!input || !insert_values || !output || rows <= 0 || cols <= 0 ||
        insert_col < 0 || insert_col > cols) {
        return -1;
    }

    int out_cols = cols + 1;

    for (int r = 0; r < rows; ++r) {
        const float *src_row = input + r * cols;
        float *dst_row = output + r * out_cols;

        for (int c = 0; c < insert_col; ++c) {
            dst_row[c] = src_row[c];
        }

        for (int c = cols - 1; c >= insert_col; --c) {
            dst_row[c + 1] = src_row[c];
        }

        dst_row[insert_col] = insert_values[r];
    }

    for (int r = 0; r < rows; ++r) {
        float row_acc = 0.0f;
        for (int c = 1; c < out_cols; ++c) {
            int idx = r * out_cols + c;
            float center = output[idx];
            float left = output[idx - 1];
            float up = (r > 0) ? output[idx - out_cols] : center;
            float up_left = (r > 0) ? output[idx - out_cols - 1] : left;

            row_acc += 0.50f * center + 0.25f * left + 0.15f * up + 0.10f * up_left;
        }
        output[r * out_cols + (out_cols - 1)] += row_acc / (float)out_cols;
    }

    return out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insert_column_with_neighborhood_sum(const float *input, int rows, int cols, int insert_col, const float *insert_values, float *output)
{
    if (!input || !insert_values || !output || rows <= 0 || cols <= 0 ||
        insert_col < 0 || insert_col > cols) {
        return -1;
    }

    int out_cols = cols + 1;

    for (int r = 0; r < rows; ++r) {
        const float *src_row = input + r * cols;
        float *dst_row = output + r * out_cols;

        int c = 0;
        while (c < insert_col) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(insert_col - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + c, vl);
            __riscv_vse32_v_f32m1(dst_row + c, v, vl);
            c += (int)vl;
        }

        int remain = cols - insert_col;
        while (remain > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
            int start = insert_col + (remain - (int)vl);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + start, vl);
            __riscv_vse32_v_f32m1(dst_row + start + 1, v, vl);
            remain -= (int)vl;
        }

        dst_row[insert_col] = insert_values[r];
    }

    for (int r = 0; r < rows; ++r) {
        float *dst_row = output + r * out_cols;
        const float *up_row = (r > 0) ? (output + (r - 1) * out_cols) : dst_row;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(out_cols - 1));
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        int c = 1;
        while (c < out_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c));

            vfloat32m1_t center = __riscv_vle32_v_f32m1(dst_row + c, vl);
            vfloat32m1_t left = __riscv_vle32_v_f32m1(dst_row + c - 1, vl);
            vfloat32m1_t up = __riscv_vle32_v_f32m1(up_row + c, vl);
            vfloat32m1_t up_left = __riscv_vle32_v_f32m1(up_row + c - 1, vl);

            vfloat32m1_t contrib = __riscv_vfmul_vf_f32m1(center, 0.50f, vl);
            contrib = __riscv_vfmacc_vf_f32m1(contrib, 0.25f, left, vl);
            contrib = __riscv_vfmacc_vf_f32m1(contrib, 0.15f, up, vl);
            contrib = __riscv_vfmacc_vf_f32m1(contrib, 0.10f, up_left, vl);

            vacc = __riscv_vfadd_vv_f32m1(vacc, contrib, vl);

            c += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float row_acc = __riscv_vfmv_f_s_f32m1_f32(vred);
        dst_row[out_cols - 1] += row_acc / (float)out_cols;
    }

    return out_cols;
}
