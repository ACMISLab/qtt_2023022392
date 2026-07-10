/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2475
 * Dataset record id: teacher::codenet_59947c8da10ad3df_variant_b::grounded_direct_v1
 * sample_id: codenet_59947c8da10ad3df_variant_b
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
void checkerboard_relaxation(int rows, int cols, float grid[rows][cols], int passes) {
    if (rows < 3 || cols < 3 || passes <= 0) {
        return;
    }

    for (int p = 0; p < passes; ++p) {
        int phase = p & 1;
        for (int i = 1; i < rows - 1; ++i) {
            int j_start = 1 + ((i + phase) & 1);
            for (int j = j_start; j < cols - 1; j += 2) {
                float north = grid[i - 1][j];
                float south = grid[i + 1][j];
                float west = grid[i][j - 1];
                float east = grid[i][j + 1];
                float center = grid[i][j];
                grid[i][j] = 0.2f * (center + north + south + west + east);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void checkerboard_relaxation(int rows, int cols, float grid[rows][cols], int passes)
{
    if (rows < 3 || cols < 3 || passes <= 0) {
        return;
    }

    for (int p = 0; p < passes; ++p) {
        int phase = p & 1;

        for (int i = 1; i < rows - 1; ++i) {
            int j_start = 1 + ((i + phase) & 1);
            int count = (cols - j_start) / 2;
            if (count <= 0) {
                continue;
            }

            float *row = grid[i];
            float *row_n = grid[i - 1];
            float *row_s = grid[i + 1];
            ptrdiff_t stride_bytes = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(float));

            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                int off = j_start + (k << 1);

                vfloat32m1_t vcenter =
                    __riscv_vlse32_v_f32m1((const float *)(row + off), stride_bytes, vl);
                vfloat32m1_t vnorth =
                    __riscv_vlse32_v_f32m1((const float *)(row_n + off), stride_bytes, vl);
                vfloat32m1_t vsouth =
                    __riscv_vlse32_v_f32m1((const float *)(row_s + off), stride_bytes, vl);
                vfloat32m1_t vwest =
                    __riscv_vlse32_v_f32m1((const float *)(row + off - 1), stride_bytes, vl);
                vfloat32m1_t veast =
                    __riscv_vlse32_v_f32m1((const float *)(row + off + 1), stride_bytes, vl);

                vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vcenter, vnorth, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vsouth, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vwest, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, veast, vl);
                vfloat32m1_t vnew = __riscv_vfmul_vf_f32m1(vsum, 0.2f, vl);

                __riscv_vsse32_v_f32m1((float *)(row + off), stride_bytes, vnew, vl);
                k += (int)vl;
            }
        }
    }
}
