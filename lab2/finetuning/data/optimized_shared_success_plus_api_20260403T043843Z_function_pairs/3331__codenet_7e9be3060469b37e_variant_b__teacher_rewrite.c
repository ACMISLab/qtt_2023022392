/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3331
 * Dataset record id: teacher::codenet_7e9be3060469b37e_variant_b::grounded_direct_v1
 * sample_id: codenet_7e9be3060469b37e_variant_b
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
void box_blur_3x3(int rows, int cols, const float *input, float *output) {
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                output[idx] = input[idx];
            } else {
                float sum = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) {
                    const float *row_ptr = input + (r + dr) * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        sum += row_ptr[c + dc];
                    }
                }
                output[idx] = sum * (1.0f / 9.0f);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void box_blur_3x3(int rows, int cols, const float *input, float *output)
{
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0) {
        return;
    }

    for (int c = 0; c < cols; ++c) {
        output[c] = input[c];
    }
    if (rows > 1) {
        int last_row_base = (rows - 1) * cols;
        for (int c = 0; c < cols; ++c) {
            output[last_row_base + c] = input[last_row_base + c];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        output[row_base] = input[row_base];
        if (cols > 1) {
            output[row_base + (cols - 1)] = input[row_base + (cols - 1)];
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    const float inv9 = 1.0f / 9.0f;
    for (int r = 1; r < rows - 1; ++r) {
        const float *prev = input + (r - 1) * cols;
        const float *curr = input + r * cols;
        const float *next = input + (r + 1) * cols;
        float *out = output + r * cols;

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vfloat32m1_t p0 = __riscv_vle32_v_f32m1(prev + c - 1, vl);
            vfloat32m1_t p1 = __riscv_vle32_v_f32m1(prev + c, vl);
            vfloat32m1_t p2 = __riscv_vle32_v_f32m1(prev + c + 1, vl);

            vfloat32m1_t m0 = __riscv_vle32_v_f32m1(curr + c - 1, vl);
            vfloat32m1_t m1 = __riscv_vle32_v_f32m1(curr + c, vl);
            vfloat32m1_t m2 = __riscv_vle32_v_f32m1(curr + c + 1, vl);

            vfloat32m1_t n0 = __riscv_vle32_v_f32m1(next + c - 1, vl);
            vfloat32m1_t n1 = __riscv_vle32_v_f32m1(next + c, vl);
            vfloat32m1_t n2 = __riscv_vle32_v_f32m1(next + c + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(p0, p1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, p2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, n0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, n1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, n2, vl);

            vfloat32m1_t blurred = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
            __riscv_vse32_v_f32m1(out + c, blurred, vl);

            c += (int)vl;
        }
    }
}
