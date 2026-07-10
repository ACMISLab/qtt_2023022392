/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6969
 * Dataset record id: teacher::codenet_991ab60f62c386c7_variant_b::grounded_direct_v1
 * sample_id: codenet_991ab60f62c386c7_variant_b
 * split: val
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
int build_matrix_neighborhood_sums(const int *input, int rows, int cols, int in_stride,
                                   int *output, int out_stride,
                                   int *prefix_rows, int prefix_stride) {
    if (input == 0 || output == 0 || prefix_rows == 0) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return 0;
    }

    int t = 1;
    while (t < cols) {
        t *= 2;
    }
    if (prefix_stride < 2 * t) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * prefix_stride;
        for (int i = 0; i < 2 * t; ++i) {
            prefix_rows[base + i] = 0;
        }
        prefix_rows[base + t - 1] = 0;

        for (int c = 0; c < cols; ++c) {
            int idx = base + t + c;
            prefix_rows[idx] = prefix_rows[idx - 1] + input[r * in_stride + c];
        }
        for (int c = cols; c < t; ++c) {
            int idx = base + t + c;
            prefix_rows[idx] = prefix_rows[idx - 1];
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * prefix_stride;
                int right = prefix_rows[base + t + c1];
                int left = prefix_rows[base + t + c0 - 1];
                sum += right - left;
            }

            output[r * out_stride + c] = sum;
        }
    }

    return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_matrix_neighborhood_sums(const int *input, int rows, int cols, int in_stride, int *output, int out_stride, int *prefix_rows, int prefix_stride)
{
    if (input == 0 || output == 0 || prefix_rows == 0) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return 0;
    }

    int t = 1;
    while (t < cols) {
        t *= 2;
    }
    if (prefix_stride < 2 * t) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * prefix_stride;

        int total = 2 * t;
        int z = 0;
        while (z < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - z));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prefix_rows + base + z), vzero, vl);
            z += (int)vl;
        }

        prefix_rows[base + t - 1] = 0;

        for (int c = 0; c < cols; ++c) {
            int idx = base + t + c;
            prefix_rows[idx] = prefix_rows[idx - 1] + input[r * in_stride + c];
        }
        if (cols < t) {
            int last = prefix_rows[base + t + cols - 1];
            int c = cols;
            while (c < t) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(t - c));
                vint32m1_t vlast = __riscv_vmv_v_x_i32m1(last, vl);
                __riscv_vse32_v_i32m1((int32_t *)(prefix_rows + base + t + c), vlast, vl);
                c += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int out_base = r * out_stride;

        {
            int c = 0;
            int c1 = (cols > 1) ? 1 : 0;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * prefix_stride;
                int right = prefix_rows[base + t + c1];
                int left = prefix_rows[base + t - 1];
                sum += right - left;
            }
            output[out_base + c] = sum;
        }

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * prefix_stride;
                    const int32_t *rowp = (const int32_t *)(prefix_rows + base);

                    vint32m1_t vright = __riscv_vle32_v_i32m1(rowp + t + c + 1, vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(rowp + t + c - 2, vl);
                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vright, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdiff, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(output + out_base + c), vsum, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int c0 = c - 1;
            int c1 = c;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * prefix_stride;
                int right = prefix_rows[base + t + c1];
                int left = prefix_rows[base + t + c0 - 1];
                sum += right - left;
            }
            output[out_base + c] = sum;
        }
    }

    return t;
}
