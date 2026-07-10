/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5141
 * Dataset record id: teacher::codenet_cad9e7b9cfaee0ef_variant_b::grounded_direct_v1
 * sample_id: codenet_cad9e7b9cfaee0ef_variant_b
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
void sieve_style_row_stencil(int rows, int cols, const unsigned char row_mask[rows], const float src[rows][cols], float dst[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = src[r][c];
        }
    }

    for (int i = 2; i < rows - 1; ++i) {
        if (row_mask[i]) {
            for (int j = 2; i * j < rows - 1; ++j) {
                int r = i * j;
                for (int c = 1; c < cols - 1; ++c) {
                    float sum = src[r][c];
                    sum += src[r][c - 1];
                    sum += src[r][c + 1];
                    sum += src[r - 1][c];
                    sum += src[r + 1][c];
                    dst[r][c] = sum * 0.2f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_style_row_stencil(int rows, int cols, const unsigned char row_mask[rows], const float src[rows][cols], float dst[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - c));
            vfloat32m2_t v = __riscv_vle32_v_f32m2(&src[r][c], vl);
            __riscv_vse32_v_f32m2(&dst[r][c], v, vl);
            c += (int)vl;
        }
    }

    for (int i = 2; i < rows - 1; ++i) {
        if (row_mask[i]) {
            for (int j = 2; i * j < rows - 1; ++j) {
                int r = i * j;
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m2((size_t)((cols - 1) - c));

                    vfloat32m2_t center = __riscv_vle32_v_f32m2(&src[r][c], vl);
                    vfloat32m2_t left = __riscv_vle32_v_f32m2(&src[r][c - 1], vl);
                    vfloat32m2_t right = __riscv_vle32_v_f32m2(&src[r][c + 1], vl);
                    vfloat32m2_t up = __riscv_vle32_v_f32m2(&src[r - 1][c], vl);
                    vfloat32m2_t down = __riscv_vle32_v_f32m2(&src[r + 1][c], vl);

                    vfloat32m2_t sum = __riscv_vfadd_vv_f32m2(center, left, vl);
                    sum = __riscv_vfadd_vv_f32m2(sum, right, vl);
                    sum = __riscv_vfadd_vv_f32m2(sum, up, vl);
                    sum = __riscv_vfadd_vv_f32m2(sum, down, vl);
                    sum = __riscv_vfmul_vf_f32m2(sum, 0.2f, vl);

                    __riscv_vse32_v_f32m2(&dst[r][c], sum, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
