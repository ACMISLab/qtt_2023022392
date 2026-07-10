/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2523
 * Dataset record id: teacher::codenet_5b0201c6ca882695_variant_b::grounded_direct_v1
 * sample_id: codenet_5b0201c6ca882695_variant_b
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
void compute_local_variance_map(const float *input, float *output, int rows, int cols, int radius)
{
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r_min = r - radius;
        int r_max = r + radius;
        if (r_min < 0) r_min = 0;
        if (r_max >= rows) r_max = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c_min = c - radius;
            int c_max = c + radius;
            if (c_min < 0) c_min = 0;
            if (c_max >= cols) c_max = cols - 1;

            float sum = 0.0f;
            float sum_sq = 0.0f;
            int count = 0;

            for (int rr = r_min; rr <= r_max; ++rr) {
                const float *row_ptr = input + rr * cols;
                for (int cc = c_min; cc <= c_max; ++cc) {
                    float v = row_ptr[cc];
                    sum += v;
                    sum_sq += v * v;
                    ++count;
                }
            }

            float mean = sum / (float)count;
            float variance = sum_sq / (float)count - mean * mean;
            if (variance < 0.0f) {
                variance = 0.0f;
            }

            output[r * cols + c] = variance;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_local_variance_map(const float *input, float *output, int rows, int cols, int radius)
{
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int r = 0; r < rows; ++r) {
        int r_min = r - radius;
        int r_max = r + radius;
        if (r_min < 0) r_min = 0;
        if (r_max >= rows) r_max = rows - 1;
        int height = r_max - r_min + 1;

        for (int c = 0; c < cols; ++c) {
            int c_min = c - radius;
            int c_max = c + radius;
            if (c_min < 0) c_min = 0;
            if (c_max >= cols) c_max = cols - 1;

            int width = c_max - c_min + 1;
            int count = width * height;

            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vsum_sq = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            for (int rr = r_min; rr <= r_max; ++rr) {
                const float *p = input + rr * cols + c_min;
                int rem = width;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(p, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, v, vl);
                    vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(v, v, vl);
                    vsum_sq = __riscv_vfadd_vv_f32m1(vsum_sq, vsq, vl);
                    p += vl;
                    rem -= (int)vl;
                }
            }

            __riscv_vsetvl_e32m1(vlmax);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            float sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax));
            float sum_sq = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsum_sq, vzero, vlmax));

            float mean = sum / (float)count;
            float variance = sum_sq / (float)count - mean * mean;
            if (variance < 0.0f) {
                variance = 0.0f;
            }

            output[r * cols + c] = variance;
        }
    }
}
