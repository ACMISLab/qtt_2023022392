/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4518
 * Dataset record id: teacher::codenet_aea0b0b9113cfb34_variant_b::grounded_direct_v1
 * sample_id: codenet_aea0b0b9113cfb34_variant_b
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
void diamond_mean_filter(const int *src, int *dst, int rows, int cols, int stride, int radius) {
    int r, c, dr, dc;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || radius < 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

            for (dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                int span = radius - (dr < 0 ? -dr : dr);

                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = src + rr * stride;
                for (dc = -span; dc <= span; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            dst[r * stride + c] = (count > 0) ? (sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void diamond_mean_filter(const int *src, int *dst, int rows, int cols, int stride, int radius)
{
    int r, c, dr;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || radius < 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

            for (dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                int abs_dr = (dr < 0) ? -dr : dr;
                int span = radius - abs_dr;

                if (rr < 0 || rr >= rows) {
                    continue;
                }

                {
                    int left = c - span;
                    int right = c + span;

                    if (left < 0) {
                        left = 0;
                    }
                    if (right >= cols) {
                        right = cols - 1;
                    }
                    if (left > right) {
                        continue;
                    }

                    {
                        const int *row_ptr = src + rr * stride + left;
                        int n = right - left + 1;
                        int i = 0;

                        count += n;

                        if (n > 0) {
                            size_t vl0 = __riscv_vsetvl_e32m1((size_t)n);
                            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

                            while (i < n) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                                vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + i, vl);
                                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                                i += (int)vl;
                            }

                            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl0);
                            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vl0);
                            size_t vl1 = __riscv_vsetvl_e32m1(1);
                            int32_t tmp;
                            __riscv_vse32_v_i32m1(&tmp, red, vl1);
                            sum += (int)tmp;
                        }
                    }
                }
            }

            dst[r * stride + c] = (count > 0) ? (sum / count) : 0;
        }
    }
}
