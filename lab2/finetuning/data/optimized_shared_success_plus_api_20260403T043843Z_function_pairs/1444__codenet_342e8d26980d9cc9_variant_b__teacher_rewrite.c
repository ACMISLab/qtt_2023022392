/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1444
 * Dataset record id: teacher::codenet_342e8d26980d9cc9_variant_b::grounded_direct_v1
 * sample_id: codenet_342e8d26980d9cc9_variant_b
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
void gap_weighted_stencil(float *matrix, int rows, int cols, const int *gaps, int gap_len, float blend) {
    if (matrix == 0 || gaps == 0 || rows <= 0 || cols <= 0 || gap_len <= 0) {
        return;
    }

    if (blend < 0.0f) {
        blend = 0.0f;
    } else if (blend > 1.0f) {
        blend = 1.0f;
    }

    const int block = 8;

    for (int g = 0; g < gap_len; ++g) {
        int gap = gaps[g];
        if (gap <= 0 || gap * 2 >= rows || gap * 2 >= cols) {
            continue;
        }

        for (int bi = gap; bi < rows - gap; bi += block) {
            int i_end = bi + block;
            if (i_end > rows - gap) {
                i_end = rows - gap;
            }

            for (int bj = gap; bj < cols - gap; bj += block) {
                int j_end = bj + block;
                if (j_end > cols - gap) {
                    j_end = cols - gap;
                }

                for (int i = bi; i < i_end; ++i) {
                    int row = i * cols;
                    int up = (i - gap) * cols;
                    int down = (i + gap) * cols;

                    for (int j = bj; j < j_end; ++j) {
                        float center = matrix[row + j];
                        float cross = matrix[up + j] + matrix[down + j]
                                    + matrix[row + (j - gap)] + matrix[row + (j + gap)];
                        float diag = matrix[up + (j - gap)] + matrix[up + (j + gap)]
                                   + matrix[down + (j - gap)] + matrix[down + (j + gap)];
                        float target = (4.0f * center + 2.0f * cross + diag) * 0.0625f;
                        matrix[row + j] = center + blend * (target - center);
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void gap_weighted_stencil(float *matrix, int rows, int cols, const int *gaps, int gap_len, float blend)
{
    if (matrix == 0 || gaps == 0 || rows <= 0 || cols <= 0 || gap_len <= 0) {
        return;
    }

    if (blend < 0.0f) {
        blend = 0.0f;
    } else if (blend > 1.0f) {
        blend = 1.0f;
    }

    const float one_minus_blend = 1.0f - blend;

    for (int g = 0; g < gap_len; ++g) {
        int gap = gaps[g];
        if (gap <= 0 || gap * 2 >= rows || gap * 2 >= cols) {
            continue;
        }

        const int j_begin = gap;
        const int j_limit = cols - gap;

        for (int i = gap; i < rows - gap; ++i) {
            int row = i * cols;
            int up = (i - gap) * cols;
            int down = (i + gap) * cols;

            int j = j_begin;
            while (j < j_limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(j_limit - j));

                const float *p_center = matrix + row + j;
                const float *p_up = matrix + up + j;
                const float *p_down = matrix + down + j;

                const float *p_left = matrix + row + (j - gap);
                const float *p_right = matrix + row + (j + gap);

                const float *p_up_left = matrix + up + (j - gap);
                const float *p_up_right = matrix + up + (j + gap);
                const float *p_down_left = matrix + down + (j - gap);
                const float *p_down_right = matrix + down + (j + gap);

                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(p_center, vl);

                vfloat32m1_t vup = __riscv_vle32_v_f32m1(p_up, vl);
                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(p_down, vl);
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(p_left, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(p_right, vl);

                vfloat32m1_t cross = __riscv_vfadd_vv_f32m1(vup, vdown, vl);
                cross = __riscv_vfadd_vv_f32m1(cross, vleft, vl);
                cross = __riscv_vfadd_vv_f32m1(cross, vright, vl);

                vfloat32m1_t vup_left = __riscv_vle32_v_f32m1(p_up_left, vl);
                vfloat32m1_t vup_right = __riscv_vle32_v_f32m1(p_up_right, vl);
                vfloat32m1_t vdown_left = __riscv_vle32_v_f32m1(p_down_left, vl);
                vfloat32m1_t vdown_right = __riscv_vle32_v_f32m1(p_down_right, vl);

                vfloat32m1_t diag = __riscv_vfadd_vv_f32m1(vup_left, vup_right, vl);
                diag = __riscv_vfadd_vv_f32m1(diag, vdown_left, vl);
                diag = __riscv_vfadd_vv_f32m1(diag, vdown_right, vl);

                vfloat32m1_t target = diag;
                target = __riscv_vfmacc_vf_f32m1(target, 2.0f, cross, vl);
                target = __riscv_vfmacc_vf_f32m1(target, 4.0f, vcenter, vl);
                target = __riscv_vfmul_vf_f32m1(target, 0.0625f, vl);

                vfloat32m1_t out = __riscv_vfmul_vf_f32m1(vcenter, one_minus_blend, vl);
                out = __riscv_vfmacc_vf_f32m1(out, blend, target, vl);

                __riscv_vse32_v_f32m1(matrix + row + j, out, vl);
                j += (int)vl;
            }
        }
    }
}
