/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7252
 * Dataset record id: teacher::codenet_2c4efeb56de3ed26_variant_b::grounded_direct_v1
 * sample_id: codenet_2c4efeb56de3ed26_variant_b
 * split: test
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
int summarize_block_smoothness(const float *mat, int rows, int cols, int stride, int block_h, int block_w, float *block_scores) {
    if (!mat || !block_scores || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = (rows + block_h - 1) / block_h;
    int block_cols = (cols + block_w - 1) / block_w;
    int out_index = 0;

    for (int br = 0; br < block_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) r1 = rows;

        for (int bc = 0; bc < block_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) c1 = cols;

            float score = 0.0f;

            for (int r = r0; r < r1; ++r) {
                int up = (r > 0) ? (r - 1) : r;
                int down = (r + 1 < rows) ? (r + 1) : r;

                for (int c = c0; c < c1; ++c) {
                    int left = (c > 0) ? (c - 1) : c;
                    int right = (c + 1 < cols) ? (c + 1) : c;

                    float center = mat[r * stride + c];
                    float lap = 4.0f * center
                              - mat[up * stride + c]
                              - mat[down * stride + c]
                              - mat[r * stride + left]
                              - mat[r * stride + right];

                    score += lap * lap;
                }
            }

            block_scores[out_index++] = score;
        }
    }

    return out_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_block_smoothness(const float *mat, int rows, int cols, int stride, int block_h, int block_w, float *block_scores)
{
    if (!mat || !block_scores || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = (rows + block_h - 1) / block_h;
    int block_cols = (cols + block_w - 1) / block_w;
    int out_index = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int br = 0; br < block_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < block_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            float score = 0.0f;
            vfloat32m1_t vacc = vzero;

            const int vec_start = (c0 > 1) ? c0 : 1;
            const int vec_end = (c1 < (cols - 1)) ? c1 : (cols - 1);

            for (int r = r0; r < r1; ++r) {
                int up = (r > 0) ? (r - 1) : r;
                int down = (r + 1 < rows) ? (r + 1) : r;

                const float *row_ptr = mat + r * stride;
                const float *up_ptr = mat + up * stride;
                const float *down_ptr = mat + down * stride;

                for (int c = c0; c < vec_start; ++c) {
                    int left = (c > 0) ? (c - 1) : c;
                    int right = (c + 1 < cols) ? (c + 1) : c;

                    float center = row_ptr[c];
                    float lap = 4.0f * center
                              - up_ptr[c]
                              - down_ptr[c]
                              - row_ptr[left]
                              - row_ptr[right];

                    score += lap * lap;
                }

                for (int c = vec_start; c < vec_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    vfloat32m1_t center_v = __riscv_vle32_v_f32m1(row_ptr + c, vl);
                    vfloat32m1_t up_v = __riscv_vle32_v_f32m1(up_ptr + c, vl);
                    vfloat32m1_t down_v = __riscv_vle32_v_f32m1(down_ptr + c, vl);
                    vfloat32m1_t left_v = __riscv_vle32_v_f32m1(row_ptr + c - 1, vl);
                    vfloat32m1_t right_v = __riscv_vle32_v_f32m1(row_ptr + c + 1, vl);

                    vfloat32m1_t lap_v = __riscv_vfmul_vf_f32m1(center_v, 4.0f, vl);
                    lap_v = __riscv_vfsub_vv_f32m1(lap_v, up_v, vl);
                    lap_v = __riscv_vfsub_vv_f32m1(lap_v, down_v, vl);
                    lap_v = __riscv_vfsub_vv_f32m1(lap_v, left_v, vl);
                    lap_v = __riscv_vfsub_vv_f32m1(lap_v, right_v, vl);

                    vacc = __riscv_vfmacc_vv_f32m1(vacc, lap_v, lap_v, vl);
                    c += (int)vl;
                }

                for (int c = vec_end; c < c1; ++c) {
                    int left = (c > 0) ? (c - 1) : c;
                    int right = (c + 1 < cols) ? (c + 1) : c;

                    float center = row_ptr[c];
                    float lap = 4.0f * center
                              - up_ptr[c]
                              - down_ptr[c]
                              - row_ptr[left]
                              - row_ptr[right];

                    score += lap * lap;
                }
            }

            if (vec_start < vec_end) {
                vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                score += __riscv_vfmv_f_s_f32m1_f32(red);
            }
            block_scores[out_index++] = score;
        }
    }

    return out_index;
}
