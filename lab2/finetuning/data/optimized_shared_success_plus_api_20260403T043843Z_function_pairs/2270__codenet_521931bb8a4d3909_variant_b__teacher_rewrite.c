/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2270
 * Dataset record id: teacher::codenet_521931bb8a4d3909_variant_b::grounded_direct_v1
 * sample_id: codenet_521931bb8a4d3909_variant_b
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
void sieve_inspired_matrix_update(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            dst[base + c] = src[base + c];
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step < limit; ++step) {
        int pivot_idx = step * cols + step;
        if (src[pivot_idx] != 0) {
            for (int k = 0; step * (k + 2) < limit; ++k) {
                int pos = step * (k + 2);

                int r0 = pos > 0 ? pos - 1 : 0;
                int r1 = pos + 1 < rows ? pos + 1 : rows - 1;
                int c0 = pos > 0 ? pos - 1 : 0;
                int c1 = pos + 1 < cols ? pos + 1 : cols - 1;

                int neighborhood_sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    int off = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        neighborhood_sum += src[off + cc];
                    }
                }

                dst[pos * cols + pos] = neighborhood_sum;

                for (int cc = pos % step; cc < cols; cc += step) {
                    int idx = pos * cols + cc;
                    dst[idx] -= src[idx] / step;
                }

                for (int rr = pos % step; rr < rows; rr += step) {
                    int idx = rr * cols + pos;
                    dst[idx] -= src[idx] / step;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_inspired_matrix_update(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        const int32_t *s = src32 + base;
        int32_t *d = dst32 + base;
        int remaining = cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t v = __riscv_vle32_v_i32m8(s, vl);
            __riscv_vse32_v_i32m8(d, v, vl);
            s += vl;
            d += vl;
            remaining -= (int)vl;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step < limit; ++step) {
        int pivot_idx = step * cols + step;
        if (src[pivot_idx] != 0) {
            for (int k = 0; step * (k + 2) < limit; ++k) {
                int pos = step * (k + 2);

                int r0 = pos > 0 ? pos - 1 : 0;
                int r1 = pos + 1 < rows ? pos + 1 : rows - 1;
                int c0 = pos > 0 ? pos - 1 : 0;
                int c1 = pos + 1 < cols ? pos + 1 : cols - 1;

                int neighborhood_sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    int off = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        neighborhood_sum += src[off + cc];
                    }
                }

                dst[pos * cols + pos] = neighborhood_sum;

                for (int cc = pos % step; cc < cols; cc += step) {
                    int idx = pos * cols + cc;
                    dst[idx] -= src[idx] / step;
                }

                for (int rr = pos % step; rr < rows; rr += step) {
                    int idx = rr * cols + pos;
                    dst[idx] -= src[idx] / step;
                }
            }
        }
    }
}
