/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4319
 * Dataset record id: teacher::codenet_a559a0ae49687eb3_variant_b::grounded_direct_v1
 * sample_id: codenet_a559a0ae49687eb3_variant_b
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
void box_filter_scalar(int rows, int cols, const float src[rows][cols], float dst[rows][cols], int radius) {
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int r_begin = i - radius;
        int r_end = i + radius;
        if (r_begin < 0) r_begin = 0;
        if (r_end >= rows) r_end = rows - 1;

        for (int j = 0; j < cols; ++j) {
            int c_begin = j - radius;
            int c_end = j + radius;
            if (c_begin < 0) c_begin = 0;
            if (c_end >= cols) c_end = cols - 1;

            float sum = 0.0f;
            int count = 0;

            for (int r = r_begin; r <= r_end; ++r) {
                for (int c = c_begin; c <= c_end; ++c) {
                    sum += src[r][c];
                    ++count;
                }
            }

            dst[i][j] = (count > 0) ? (sum / (float)count) : src[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void box_filter_scalar(int rows, int cols, const float src[rows][cols], float dst[rows][cols], int radius)
{
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int r_begin = i - radius;
        int r_end = i + radius;
        if (r_begin < 0) r_begin = 0;
        if (r_end >= rows) r_end = rows - 1;

        for (int j = 0; j < cols; ++j) {
            int c_begin = j - radius;
            int c_end = j + radius;
            if (c_begin < 0) c_begin = 0;
            if (c_end >= cols) c_end = cols - 1;

            const int width = c_end - c_begin + 1;
            const int height = r_end - r_begin + 1;
            const int count = width * height;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            for (int r = r_begin; r <= r_end; ++r) {
                const float *p = &src[r][c_begin];
                int remaining = width;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(p, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);

                    p += vl;
                    remaining -= (int)vl;
                }
            }

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float sum = 0.0f;
            __riscv_vse32_v_f32m1(&sum, red, 1);

            dst[i][j] = (count > 0) ? (sum / (float)count) : src[i][j];
        }
    }
}
