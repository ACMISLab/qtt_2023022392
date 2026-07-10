/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2319
 * Dataset record id: teacher::codenet_54247045380c53da_variant_b::grounded_direct_v1
 * sample_id: codenet_54247045380c53da_variant_b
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
void smooth_grid_with_sentinel_border(const float *input, float *output, int rows, int cols)
{
    if (input == 0 || output == 0 || rows < 3 || cols < 3) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_off + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                output[idx] = -1.0f;
            } else {
                float sum = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nrow_off = (r + dr) * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        sum += input[nrow_off + c + dc];
                    }
                }
                output[idx] = sum * (1.0f / 9.0f);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_grid_with_sentinel_border(const float *input, float *output, int rows, int cols)
{
    if (input == 0 || output == 0 || rows < 3 || cols < 3) {
        return;
    }

    int last_row_off = (rows - 1) * cols;
    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vfloat32m1_t vneg1 = __riscv_vfmv_v_f_f32m1(-1.0f, vl);
        __riscv_vse32_v_f32m1(output + c, vneg1, vl);
        __riscv_vse32_v_f32m1(output + last_row_off + c, vneg1, vl);
        c += (int)vl;
    }

    const float inv9 = 1.0f / 9.0f;

    for (int r = 1; r < rows - 1; ++r) {
        int row_off = r * cols;
        output[row_off] = -1.0f;
        output[row_off + cols - 1] = -1.0f;

        const float *row_above = input + (r - 1) * cols;
        const float *row_mid = input + r * cols;
        const float *row_below = input + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_above + c - 1, vl);
            vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_above + c, vl);
            vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_above + c + 1, vl);

            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_mid + c - 1, vl);
            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_mid + c, vl);
            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_mid + c + 1, vl);

            vfloat32m1_t d0 = __riscv_vle32_v_f32m1(row_below + c - 1, vl);
            vfloat32m1_t d1 = __riscv_vle32_v_f32m1(row_below + c, vl);
            vfloat32m1_t d2 = __riscv_vle32_v_f32m1(row_below + c + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d2, vl);

            vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
            __riscv_vse32_v_f32m1(output + row_off + c, avg, vl);

            c += (int)vl;
        }
    }
}
