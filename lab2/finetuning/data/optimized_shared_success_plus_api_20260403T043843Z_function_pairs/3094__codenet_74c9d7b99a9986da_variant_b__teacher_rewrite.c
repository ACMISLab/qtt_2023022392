/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3094
 * Dataset record id: teacher::codenet_74c9d7b99a9986da_variant_b::grounded_direct_v1
 * sample_id: codenet_74c9d7b99a9986da_variant_b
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
void accumulate_harmonic_rows(const float *matrix, float *accum, int rows, int cols)
{
    if (!matrix || !accum || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows * cols; ++i) {
        accum[i] = matrix[i];
    }

    for (int r = 2; r < rows; ++r) {
        int pivot_col = r % cols;
        float gate = matrix[r * cols + pivot_col];
        if (gate > 0.0f) {
            for (int c = 2 * r; c < rows; c += r) {
                int src_base = r * cols;
                int dst_base = c * cols;

                int j = 0;
                for (; j + 3 < cols; j += 4) {
                    accum[dst_base + j]     += matrix[src_base + j]     * gate * 0.125f;
                    accum[dst_base + j + 1] += matrix[src_base + j + 1] * gate * 0.125f;
                    accum[dst_base + j + 2] += matrix[src_base + j + 2] * gate * 0.125f;
                    accum[dst_base + j + 3] += matrix[src_base + j + 3] * gate * 0.125f;
                }
                for (; j < cols; ++j) {
                    accum[dst_base + j] += matrix[src_base + j] * gate * 0.125f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_harmonic_rows(const float *matrix, float *accum, int rows, int cols)
{
    if (!matrix || !accum || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(matrix + idx, vl);
        __riscv_vse32_v_f32m1(accum + idx, v, vl);
        idx += (int)vl;
    }

    for (int r = 2; r < rows; ++r) {
        int src_base = r * cols;
        int pivot_col = r % cols;
        float gate = matrix[src_base + pivot_col];
        if (gate > 0.0f) {
            float scale = gate * 0.125f;
            for (int c = 2 * r; c < rows; c += r) {
                int dst_base = c * cols;
                int j = 0;
                while (j < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                    vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(matrix + src_base + j, vl);
                    vfloat32m1_t vdst = __riscv_vle32_v_f32m1(accum + dst_base + j, vl);
                    vdst = __riscv_vfmacc_vf_f32m1(vdst, scale, vsrc, vl);
                    __riscv_vse32_v_f32m1(accum + dst_base + j, vdst, vl);
                    j += (int)vl;
                }
            }
        }
    }
}
