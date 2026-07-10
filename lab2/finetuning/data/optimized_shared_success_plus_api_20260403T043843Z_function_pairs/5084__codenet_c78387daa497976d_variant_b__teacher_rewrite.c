/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5084
 * Dataset record id: teacher::codenet_c78387daa497976d_variant_b::grounded_direct_v1
 * sample_id: codenet_c78387daa497976d_variant_b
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
void reorder_rows_by_local_block_sum(float *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows < 2 || cols < 1 || stride < cols) {
        return;
    }

    int pass, r, c, k;
    for (pass = 0; pass < rows - 1; ++pass) {
        for (r = 0; r < rows - pass - 1; ++r) {
            const float *top0 = matrix + r * stride;
            const float *bot0 = matrix + ((r + 1 < rows) ? (r + 1) * stride : r * stride);
            const float *top1 = matrix + (r + 1) * stride;
            const float *bot1 = matrix + ((r + 2 < rows) ? (r + 2) * stride : (r + 1) * stride);
            float score0 = 0.0f;
            float score1 = 0.0f;

            if (cols == 1) {
                score0 = top0[0] + bot0[0];
                score1 = top1[0] + bot1[0];
            } else {
                for (c = 0; c < cols - 1; ++c) {
                    score0 += top0[c] + top0[c + 1] + bot0[c] + bot0[c + 1];
                    score1 += top1[c] + top1[c + 1] + bot1[c] + bot1[c + 1];
                }
            }

            if (score0 < score1) {
                float *row_a = matrix + r * stride;
                float *row_b = matrix + (r + 1) * stride;
                for (k = 0; k < cols; ++k) {
                    float tmp = row_a[k];
                    row_a[k] = row_b[k];
                    row_b[k] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_rows_by_local_block_sum(float *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 2 || cols < 1 || stride < cols) {
        return;
    }

    for (int pass = 0; pass < rows - 1; ++pass) {
        for (int r = 0; r < rows - pass - 1; ++r) {
            const float *top0 = matrix + r * stride;
            const float *bot0 = matrix + ((r + 1 < rows) ? (r + 1) * stride : r * stride);
            const float *top1 = matrix + (r + 1) * stride;
            const float *bot1 = matrix + ((r + 2 < rows) ? (r + 2) * stride : (r + 1) * stride);
            float score0 = 0.0f;
            float score1 = 0.0f;

            if (cols == 1) {
                score0 = top0[0] + bot0[0];
                score1 = top1[0] + bot1[0];
            } else {
                int n = cols - 1;
                int c = 0;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
                vfloat32m1_t vsum0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                vfloat32m1_t vsum1 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

                while (c < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));

                    vfloat32m1_t t00 = __riscv_vle32_v_f32m1(top0 + c, vl);
                    vfloat32m1_t t01 = __riscv_vle32_v_f32m1(top0 + c + 1, vl);
                    vfloat32m1_t b00 = __riscv_vle32_v_f32m1(bot0 + c, vl);
                    vfloat32m1_t b01 = __riscv_vle32_v_f32m1(bot0 + c + 1, vl);

                    vfloat32m1_t s0 = __riscv_vfadd_vv_f32m1(t00, t01, vl);
                    s0 = __riscv_vfadd_vv_f32m1(s0, b00, vl);
                    s0 = __riscv_vfadd_vv_f32m1(s0, b01, vl);
                    vsum0 = __riscv_vfadd_vv_f32m1(vsum0, s0, vl);

                    vfloat32m1_t t10 = __riscv_vle32_v_f32m1(top1 + c, vl);
                    vfloat32m1_t t11 = __riscv_vle32_v_f32m1(top1 + c + 1, vl);
                    vfloat32m1_t b10 = __riscv_vle32_v_f32m1(bot1 + c, vl);
                    vfloat32m1_t b11 = __riscv_vle32_v_f32m1(bot1 + c + 1, vl);

                    vfloat32m1_t s1 = __riscv_vfadd_vv_f32m1(t10, t11, vl);
                    s1 = __riscv_vfadd_vv_f32m1(s1, b10, vl);
                    s1 = __riscv_vfadd_vv_f32m1(s1, b11, vl);
                    vsum1 = __riscv_vfadd_vv_f32m1(vsum1, s1, vl);

                    c += (int)vl;
                }

                __riscv_vsetvl_e32m1(vlmax);
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                vfloat32m1_t r0 = __riscv_vfredosum_vs_f32m1_f32m1(vsum0, vzero, vlmax);
                vfloat32m1_t r1 = __riscv_vfredosum_vs_f32m1_f32m1(vsum1, vzero, vlmax);
                score0 = __riscv_vfmv_f_s_f32m1_f32(r0);
                score1 = __riscv_vfmv_f_s_f32m1_f32(r1);
            }

            if (score0 < score1) {
                float *row_a = matrix + r * stride;
                float *row_b = matrix + (r + 1) * stride;
                int k = 0;

                while (k < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - k));
                    vfloat32m1_t va = __riscv_vle32_v_f32m1(row_a + k, vl);
                    vfloat32m1_t vb = __riscv_vle32_v_f32m1(row_b + k, vl);
                    __riscv_vse32_v_f32m1(row_a + k, vb, vl);
                    __riscv_vse32_v_f32m1(row_b + k, va, vl);
                    k += (int)vl;
                }
            }
        }
    }
}
