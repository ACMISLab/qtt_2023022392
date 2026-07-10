/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3706
 * Dataset record id: teacher::codenet_8e335221f91b9520_variant_b::grounded_direct_v1
 * sample_id: codenet_8e335221f91b9520_variant_b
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
void gap_block_relaxation(const float *input, float *output, int rows, int cols, int shrink)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    if (shrink < 2) {
        shrink = 2;
    }

    int total = rows * cols;
    int k = 0;
    while (k < total) {
        output[k] = input[k];
        k++;
    }

    int min_side = rows < cols ? rows : cols;
    int gap = min_side;

    while (gap > 1) {
        gap /= shrink;
        if (gap < 1) {
            gap = 1;
        }

        int r = 0;
        while ((r + gap) < rows) {
            int c = 0;
            while ((c + gap) < cols) {
                int p0 = r * cols + c;
                int p1 = p0 + gap;
                int p2 = (r + gap) * cols + c;
                int p3 = p2 + gap;

                float avg = (output[p0] + output[p1] + output[p2] + output[p3]) * 0.25f;

                output[p0] = 0.5f * output[p0] + 0.5f * avg;
                output[p1] = 0.5f * output[p1] + 0.5f * avg;
                output[p2] = 0.5f * output[p2] + 0.5f * avg;
                output[p3] = 0.5f * output[p3] + 0.5f * avg;

                c++;
            }
            r++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void gap_block_relaxation(const float *input, float *output, int rows, int cols, int shrink)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    if (shrink < 2) {
        shrink = 2;
    }

    int total = rows * cols;
    int k = 0;
    while (k < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - k));
        vfloat32m8_t vin = __riscv_vle32_v_f32m8(input + k, vl);
        __riscv_vse32_v_f32m8(output + k, vin, vl);
        k += (int)vl;
    }

    int min_side = rows < cols ? rows : cols;
    int gap = min_side;

    while (gap > 1) {
        gap /= shrink;
        if (gap < 1) {
            gap = 1;
        }

        int r = 0;
        while ((r + gap) < rows) {
            float *row0 = output + r * cols;
            float *row1 = output + (r + gap) * cols;
            int c = 0;
            int c_end = cols - gap;

            while (c < c_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                if ((int)vl > gap) {
                    vl = __riscv_vsetvl_e32m1((size_t)gap);
                }

                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(row0 + c, vl);
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(row0 + c + gap, vl);
                vfloat32m1_t v2 = __riscv_vle32_v_f32m1(row1 + c, vl);
                vfloat32m1_t v3 = __riscv_vle32_v_f32m1(row1 + c + gap, vl);

                vfloat32m1_t s01 = __riscv_vfadd_vv_f32m1(v0, v1, vl);
                vfloat32m1_t s23 = __riscv_vfadd_vv_f32m1(v2, v3, vl);
                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(s01, s23, vl);
                vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, 0.25f, vl);

                vfloat32m1_t n0 = __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(v0, avg, vl), 0.5f, vl);
                vfloat32m1_t n1 = __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(v1, avg, vl), 0.5f, vl);
                vfloat32m1_t n2 = __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(v2, avg, vl), 0.5f, vl);
                vfloat32m1_t n3 = __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(v3, avg, vl), 0.5f, vl);

                __riscv_vse32_v_f32m1(row0 + c, n0, vl);
                __riscv_vse32_v_f32m1(row0 + c + gap, n1, vl);
                __riscv_vse32_v_f32m1(row1 + c, n2, vl);
                __riscv_vse32_v_f32m1(row1 + c + gap, n3, vl);

                c += (int)vl;
            }

            r++;
        }
    }
}
