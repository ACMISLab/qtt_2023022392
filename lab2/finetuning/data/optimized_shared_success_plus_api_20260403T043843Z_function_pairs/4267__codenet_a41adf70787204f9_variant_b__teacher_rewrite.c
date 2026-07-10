/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4267
 * Dataset record id: teacher::codenet_a41adf70787204f9_variant_b::grounded_direct_v1
 * sample_id: codenet_a41adf70787204f9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int neighborhood_pyramid_accumulate(const int *matrix, int rows, int cols, int stride,
                                    int max_radius, int *accum, int accum_stride) {
    if (matrix == 0 || accum == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || accum_stride < cols || max_radius <= 0) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            accum[r * accum_stride + c] = 0;
            ++c;
        }
        ++r;
    }

    int radius = max_radius;
    int level_count = 0;
    while (radius != 0) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = c - radius;
                int c1 = c + radius;
                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                int local_sum = 0;
                int rr = r0;
                while (rr <= r1) {
                    int base = rr * stride;
                    int cc = c0;
                    while (cc <= c1) {
                        local_sum += matrix[base + cc];
                        ++cc;
                    }
                    ++rr;
                }

                accum[r * accum_stride + c] += local_sum;
                ++c;
            }
            ++r;
        }

        radius /= 2;
        ++level_count;
    }

    return level_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_pyramid_accumulate(const int *matrix, int rows, int cols, int stride, int max_radius, int *accum,
                                  int accum_stride)
{
    if (matrix == 0 || accum == 0 || rows <= 0 || cols <= 0 || stride < cols || accum_stride < cols ||
        max_radius <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(accum + r * accum_stride + c), vz, vl);
            c += (int)vl;
        }
    }

    int radius = max_radius;
    int level_count = 0;
    while (radius != 0) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = c - radius;
                int c1 = c + radius;
                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                int local_sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int32_t *row_ptr = (const int32_t *)(matrix + rr * stride + c0);
                    const size_t len = (size_t)(c1 - c0 + 1);

                    const size_t vlmax = __riscv_vsetvl_e32m1(len);
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
                    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

                    size_t idx = 0;
                    size_t remaining = len;
                    while (remaining > 0) {
                        const size_t vl = __riscv_vsetvl_e32m1(remaining);
                        const vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + idx, vl);
                        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
                        idx += vl;
                        remaining -= vl;
                    }

                    __riscv_vsetvl_e32m1(vlmax);
                    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
                    local_sum += __riscv_vmv_x_s_i32m1_i32(red);
                }

                accum[r * accum_stride + c] += local_sum;
            }
        }

        radius /= 2;
        ++level_count;
    }

    return level_count;
}
