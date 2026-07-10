/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4951
 * Dataset record id: teacher::codenet_c1a4556c8f0940f9_variant_b::grounded_direct_v1
 * sample_id: codenet_c1a4556c8f0940f9_variant_b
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
void left_neighborhood_blur_blocked(const float *src, float *dst, int rows, int cols, int stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    const int block_rows = 4;
    const int block_cols = 8;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows < rows ? br + block_rows : rows;
        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols < cols ? bc + block_cols : cols;
            for (int r = br; r < r_end; ++r) {
                const float *row_src = src + r * stride;
                float *row_dst = dst + r * stride;
                for (int c = bc; c < c_end; ++c) {
                    int max = c < 9 ? c : 9;
                    float weighted_sum = 0.0f;
                    float weight_total = 0.0f;
                    for (int j = 0; j <= max; ++j) {
                        float w = (float)(max + 1 - j);
                        weighted_sum += row_src[c - j] * w;
                        weight_total += w;
                    }
                    row_dst[c] = weight_total > 0.0f ? (weighted_sum / weight_total) : row_src[c];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void left_neighborhood_blur_blocked(const float *src, float *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    const int block_rows = 4;
    const int block_cols = 8;
    const float inv_w10 = 1.0f / 55.0f;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows < rows ? br + block_rows : rows;
        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols < cols ? bc + block_cols : cols;
            for (int r = br; r < r_end; ++r) {
                const float *row_src = src + r * stride;
                float *row_dst = dst + r * stride;

                int scalar_end = c_end < 9 ? c_end : 9;
                for (int c = bc; c < scalar_end; ++c) {
                    int max = c < 9 ? c : 9;
                    float weighted_sum = 0.0f;
                    float weight_total = 0.0f;
                    for (int j = 0; j <= max; ++j) {
                        float w = (float)(max + 1 - j);
                        weighted_sum += row_src[c - j] * w;
                        weight_total += w;
                    }
                    row_dst[c] = weight_total > 0.0f ? (weighted_sum / weight_total) : row_src[c];
                }

                int c = bc > 9 ? bc : 9;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    vfloat32m1_t acc = __riscv_vfmul_vf_f32m1(
                        __riscv_vle32_v_f32m1(row_src + c, vl), 10.0f, vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 9.0f, __riscv_vle32_v_f32m1(row_src + c - 1, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 8.0f, __riscv_vle32_v_f32m1(row_src + c - 2, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 7.0f, __riscv_vle32_v_f32m1(row_src + c - 3, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 6.0f, __riscv_vle32_v_f32m1(row_src + c - 4, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 5.0f, __riscv_vle32_v_f32m1(row_src + c - 5, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 4.0f, __riscv_vle32_v_f32m1(row_src + c - 6, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 3.0f, __riscv_vle32_v_f32m1(row_src + c - 7, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 2.0f, __riscv_vle32_v_f32m1(row_src + c - 8, vl), vl);
                    acc = __riscv_vfmacc_vf_f32m1(
                        acc, 1.0f, __riscv_vle32_v_f32m1(row_src + c - 9, vl), vl);

                    vfloat32m1_t out = __riscv_vfmul_vf_f32m1(acc, inv_w10, vl);
                    __riscv_vse32_v_f32m1(row_dst + c, out, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
