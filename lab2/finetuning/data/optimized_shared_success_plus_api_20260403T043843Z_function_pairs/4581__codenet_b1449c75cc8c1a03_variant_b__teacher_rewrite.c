/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4581
 * Dataset record id: teacher::codenet_b1449c75cc8c1a03_variant_b::grounded_direct_v1
 * sample_id: codenet_b1449c75cc8c1a03_variant_b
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
void sort_rows_by_local_neighborhood(float *matrix, int rows, int cols) {
    if (matrix == 0 || rows <= 1 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows - 1; ++i) {
        for (int j = i + 1; j < rows; ++j) {
            float score_i = 0.0f;
            float score_j = 0.0f;

            for (int c = 0; c < cols; ++c) {
                int left = (c > 0) ? (c - 1) : c;
                int right = (c + 1 < cols) ? (c + 1) : c;

                float i_left = matrix[i * cols + left];
                float i_mid = matrix[i * cols + c];
                float i_right = matrix[i * cols + right];

                float j_left = matrix[j * cols + left];
                float j_mid = matrix[j * cols + c];
                float j_right = matrix[j * cols + right];

                score_i += i_left + i_mid + i_right;
                score_j += j_left + j_mid + j_right;
            }

            if (score_i < score_j) {
                for (int c = 0; c < cols; ++c) {
                    float tmp = matrix[i * cols + c];
                    matrix[i * cols + c] = matrix[j * cols + c];
                    matrix[j * cols + c] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort_rows_by_local_neighborhood(float *matrix, int rows, int cols)
{
    if (matrix == 0 || rows <= 1 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows - 1; ++i) {
        for (int j = i + 1; j < rows; ++j) {
            float *row_i = matrix + i * cols;
            float *row_j = matrix + j * cols;
            float score_i = 0.0f;
            float score_j = 0.0f;

            if (cols == 1) {
                score_i = row_i[0] * 3.0f;
                score_j = row_j[0] * 3.0f;
            } else {
                score_i += row_i[0] * 2.0f + row_i[1];
                score_j += row_j[0] * 2.0f + row_j[1];
                score_i += row_i[cols - 2] + row_i[cols - 1] * 2.0f;
                score_j += row_j[cols - 2] + row_j[cols - 1] * 2.0f;

                const int inner = cols - 2;
                if (inner > 0) {
                    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner);
                    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
                    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                    const ptrdiff_t stride_bytes = (ptrdiff_t)sizeof(float);

                    vfloat32m1_t vacc_i = vzero;
                    vfloat32m1_t vacc_j = vzero;

                    for (int c0 = 1; c0 < cols - 1; c0 += (int)vlmax) {
                        size_t remaining = (size_t)(cols - 1 - c0);
                        size_t chunk = remaining < vlmax ? remaining : vlmax;
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);

                        vfloat32m1_t il = __riscv_vlse32_v_f32m1_m(m, row_i + (c0 - 1), stride_bytes, vlmax);
                        vfloat32m1_t im = __riscv_vlse32_v_f32m1_m(m, row_i + c0, stride_bytes, vlmax);
                        vfloat32m1_t ir = __riscv_vlse32_v_f32m1_m(m, row_i + (c0 + 1), stride_bytes, vlmax);
                        il = __riscv_vmerge_vvm_f32m1(vzero, il, m, vlmax);
                        im = __riscv_vmerge_vvm_f32m1(vzero, im, m, vlmax);
                        ir = __riscv_vmerge_vvm_f32m1(vzero, ir, m, vlmax);
                        vfloat32m1_t isum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(il, im, vlmax), ir, vlmax);
                        vacc_i = __riscv_vfadd_vv_f32m1(vacc_i, isum, vlmax);

                        vfloat32m1_t jl = __riscv_vlse32_v_f32m1_m(m, row_j + (c0 - 1), stride_bytes, vlmax);
                        vfloat32m1_t jm = __riscv_vlse32_v_f32m1_m(m, row_j + c0, stride_bytes, vlmax);
                        vfloat32m1_t jr = __riscv_vlse32_v_f32m1_m(m, row_j + (c0 + 1), stride_bytes, vlmax);
                        jl = __riscv_vmerge_vvm_f32m1(vzero, jl, m, vlmax);
                        jm = __riscv_vmerge_vvm_f32m1(vzero, jm, m, vlmax);
                        jr = __riscv_vmerge_vvm_f32m1(vzero, jr, m, vlmax);
                        vfloat32m1_t jsum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(jl, jm, vlmax), jr, vlmax);
                        vacc_j = __riscv_vfadd_vv_f32m1(vacc_j, jsum, vlmax);
                    }

                    score_i += __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vacc_i, vzero, vlmax));
                    score_j += __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vacc_j, vzero, vlmax));
                }
            }

            if (score_i < score_j) {
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vfloat32m1_t vi = __riscv_vle32_v_f32m1(row_i + c, vl);
                    vfloat32m1_t vj = __riscv_vle32_v_f32m1(row_j + c, vl);
                    __riscv_vse32_v_f32m1(row_i + c, vj, vl);
                    __riscv_vse32_v_f32m1(row_j + c, vi, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
