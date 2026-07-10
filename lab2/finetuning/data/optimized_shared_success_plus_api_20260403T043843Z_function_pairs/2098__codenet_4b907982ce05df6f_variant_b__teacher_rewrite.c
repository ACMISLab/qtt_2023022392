/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2098
 * Dataset record id: teacher::codenet_4b907982ce05df6f_variant_b::grounded_direct_v1
 * sample_id: codenet_4b907982ce05df6f_variant_b
 * split: train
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
int blur3x3_interior(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            dst[r * cols + c] = 0.0f;
        }
    }

    for (int r = 1; r < rows - 1; r++) {
        for (int c = 1; c < cols - 1; c++) {
            float sum = 0.0f;
            for (int dr = -1; dr <= 1; dr++) {
                for (int dc = -1; dc <= 1; dc++) {
                    sum += src[(r + dr) * cols + (c + dc)];
                }
            }
            dst[r * cols + c] = sum / 9.0f;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blur3x3_interior(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }

    {
        size_t total = (size_t)rows * (size_t)cols;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(dst + idx, vz, vl);
            idx += vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const float inv9 = 1.0f / 9.0f;

    for (int r = 1; r < rows - 1; r++) {
        const float *row_m1 = src + (r - 1) * cols;
        const float *row_0  = src + r * cols;
        const float *row_p1 = src + (r + 1) * cols;
        float *out_row = dst + r * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_m1 + (c - 1), vl);
            vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_m1 + c, vl);
            vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_m1 + (c + 1), vl);

            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_0 + (c - 1), vl);
            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_0 + c, vl);
            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_0 + (c + 1), vl);

            vfloat32m1_t d0 = __riscv_vle32_v_f32m1(row_p1 + (c - 1), vl);
            vfloat32m1_t d1 = __riscv_vle32_v_f32m1(row_p1 + c, vl);
            vfloat32m1_t d2 = __riscv_vle32_v_f32m1(row_p1 + (c + 1), vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d2, vl);

            vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
            __riscv_vse32_v_f32m1(out_row + c, avg, vl);

            c += (int)vl;
        }
    }

    return 0;
}
