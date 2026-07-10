/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0456
 * Dataset record id: teacher::codenet_0ae213ea6e043e36_variant_b::grounded_direct_v1
 * sample_id: codenet_0ae213ea6e043e36_variant_b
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
void accumulate_block_neighborhood(const float *src, float *dst, int rows, int cols, int radius) {
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    int span = radius + 1;
    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = 0; dr < span && dr <= r; ++dr) {
                        int rr = r - dr;
                        const float *row_ptr = src + rr * cols;
                        for (int dc = 0; dc < span && dc <= c; ++dc) {
                            sum += row_ptr[c - dc];
                            ++count;
                        }
                    }
                    dst[r * cols + c] = count > 0 ? (sum / (float)count) : 0.0f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_block_neighborhood(const float *src, float *dst, int rows, int cols, int radius)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    int span = radius + 1;

    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                int r_span = span;
                if (r_span > r + 1) {
                    r_span = r + 1;
                }
                for (int c = bc; c < c_end; ++c) {
                    int c_span = span;
                    if (c_span > c + 1) {
                        c_span = c + 1;
                    }
                    int count = r_span * c_span;

                    float sum = 0.0f;
                    for (int dr = 0; dr < r_span; ++dr) {
                        int rr = r - dr;
                        const float *row_ptr = src + (size_t)rr * (size_t)cols;
                        const float *p = row_ptr + c;
                        int remaining = c_span;

                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                            vfloat32m1_t v =
                                __riscv_vlse32_v_f32m1(p, -(ptrdiff_t)sizeof(float), vl);

                            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(sum, vl);
                            vfloat32m1_t vred =
                                __riscv_vfredosum_vs_f32m1_f32m1(v, vinit, vl);
                            float reduced[1];
                            __riscv_vse32_v_f32m1(reduced, vred, 1);
                            sum = reduced[0];

                            remaining -= (int)vl;
                            if (remaining > 0) {
                                p -= (ptrdiff_t)vl;
                            }
                        }
                    }

                    dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                }
            }
        }
    }
}
