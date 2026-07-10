/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4261
 * Dataset record id: teacher::codenet_a3a9ee0b82ef2b60_variant_b::grounded_direct_v1
 * sample_id: codenet_a3a9ee0b82ef2b60_variant_b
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
void matrix_partition_block_blur(const float *src, float *dst, int rows, int cols, float pivot)
{
    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int i = 0;
        int j = cols - 1;

        if (cols > 0) {
            do {
                while (i <= j && src[base + i] <= pivot) {
                    dst[base + i] = src[base + i];
                    i++;
                }
                while (i <= j && src[base + j] > pivot) {
                    dst[base + j] = src[base + j];
                    j--;
                }
                if (i <= j) {
                    float left_val = src[base + i];
                    float right_val = src[base + j];
                    dst[base + i] = right_val;
                    dst[base + j] = left_val;
                    i++;
                    j--;
                }
            } while (i <= j);
        }

        r++;
    }

    r = 1;
    while (r < rows) {
        int c = 1;
        while (c < cols) {
            int idx = r * cols + c;
            float sum2x2 = dst[idx] + dst[idx - 1] + dst[idx - cols] + dst[idx - cols - 1];
            dst[idx] = 0.25f * sum2x2;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_partition_block_blur(const float *src, float *dst, int rows, int cols, float pivot)
{
    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int i = 0;
        int j = cols - 1;

        if (cols > 0) {
            do {
                while (i <= j && src[base + i] <= pivot) {
                    dst[base + i] = src[base + i];
                    i++;
                }
                while (i <= j && src[base + j] > pivot) {
                    dst[base + j] = src[base + j];
                    j--;
                }
                if (i <= j) {
                    float left_val = src[base + i];
                    float right_val = src[base + j];
                    dst[base + i] = right_val;
                    dst[base + j] = left_val;
                    i++;
                    j--;
                }
            } while (i <= j);
        }

        r++;
    }

    r = 1;
    while (r < rows) {
        int row_base = r * cols;
        int prev_base = (r - 1) * cols;
        int c = 1;
        float carry = dst[row_base];

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vfloat32m1_t v_cur = __riscv_vle32_v_f32m1(dst + row_base + c, vl);
            vfloat32m1_t v_up = __riscv_vle32_v_f32m1(dst + prev_base + c, vl);
            vfloat32m1_t v_up_left = __riscv_vle32_v_f32m1(dst + prev_base + c - 1, vl);

            vfloat32m1_t v_sum = __riscv_vfadd_vv_f32m1(v_cur, v_up, vl);
            v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_up_left, vl);
            vfloat32m1_t v_base = __riscv_vfmul_vf_f32m1(v_sum, 0.25f, vl);
            __riscv_vse32_v_f32m1(dst + row_base + c, v_base, vl);
            dst[row_base + c] = dst[row_base + c] + 0.25f * carry;

            vfloat32m1_t v_out = __riscv_vle32_v_f32m1(dst + row_base + c, vl);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            float factor = 0.25f;
            for (size_t step = 1; step < vl; step <<= 1) {
                vfloat32m1_t v_shift = __riscv_vslideup_vx_f32m1(vzero, v_out, step, vl);
                v_shift = __riscv_vfmul_vf_f32m1(v_shift, factor, vl);
                v_out = __riscv_vfadd_vv_f32m1(v_out, v_shift, vl);
                factor *= factor;
            }

            __riscv_vse32_v_f32m1(dst + row_base + c, v_out, vl);
            carry = dst[row_base + c + (int)vl - 1];

            c += (int)vl;
        }

        r++;
    }
}
