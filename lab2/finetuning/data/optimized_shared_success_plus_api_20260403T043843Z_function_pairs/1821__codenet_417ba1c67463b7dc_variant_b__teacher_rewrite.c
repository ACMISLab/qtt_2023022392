/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1821
 * Dataset record id: teacher::codenet_417ba1c67463b7dc_variant_b::grounded_direct_v1
 * sample_id: codenet_417ba1c67463b7dc_variant_b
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
int local_window_accumulate(const int *matrix, int rows, int cols, int stride,
                            int radius, int threshold, int *window_sum, int out_stride) {
    if (!matrix || !window_sum || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }

    int hit_count = 0;
    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *p = matrix + rr * stride + c0;
                int cc = c0;
                while (cc <= c1) {
                    sum += *p;
                    ++p;
                    ++cc;
                }
            }

            window_sum[r * out_stride + c] = sum;
            if (sum >= threshold) {
                hit_count += 1;
            }
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int local_window_accumulate(const int *matrix, int rows, int cols, int stride, int radius, int threshold, int *window_sum, int out_stride)
{
    if (!matrix || !window_sum || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }

    int hit_count = 0;
    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        int *out_row = window_sum + r * out_stride;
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
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int rr = r0; rr <= r1; ++rr) {
                const int *p = matrix + rr * stride + c0;
                int k = 0;
                while (k < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - k));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + k), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    k += (int)vl;
                }
            }

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            int sum = __riscv_vmv_x_s_i32m1_i32(vred);

            out_row[c] = sum;
            if (sum >= threshold) {
                hit_count += 1;
            }
        }
    }

    return hit_count;
}
