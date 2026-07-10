/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0420
 * Dataset record id: teacher::codenet_0996cfa4b9722590_variant_b::grounded_direct_v1
 * sample_id: codenet_0996cfa4b9722590_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int compute_neighborhood_delta(const int *input, int *output, int rows, int cols, int radius) {
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 1) {
        return 0;
    }

    int positive_count = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int sum = 0;
            int count = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = input + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            int idx = r * cols + c;
            int avg = sum / count;
            output[idx] = avg - input[idx];
            if (output[idx] > 0) {
                ++positive_count;
            }
        }
    }

    return positive_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_neighborhood_delta(const int *input, int *output, int rows, int cols, int radius)
{
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 1) {
        return 0;
    }

    int positive_count = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        int rspan = r1 - r0 + 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            int width = c1 - c0 + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int32_t *p = (const int32_t *)(input + rr * cols + c0);
                int remaining = width;

                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (remaining >= (int)vlmax) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    p += vlmax;
                    remaining -= (int)vlmax;
                }

                if (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vlmax);

                int32_t partial = 0;
                __riscv_vse32_v_i32m1(&partial, red, (size_t)1);
                sum += (int)partial;
            }

            int idx = r * cols + c;
            int count = rspan * width;
            int avg = sum / count;
            int delta = avg - input[idx];
            output[idx] = delta;
            if (delta > 0) {
                ++positive_count;
            }
        }
    }

    return positive_count;
}
