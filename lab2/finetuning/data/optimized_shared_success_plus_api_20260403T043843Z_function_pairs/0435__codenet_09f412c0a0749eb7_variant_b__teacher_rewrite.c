/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0435
 * Dataset record id: teacher::codenet_09f412c0a0749eb7_variant_b::grounded_direct_v1
 * sample_id: codenet_09f412c0a0749eb7_variant_b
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
int build_block_gcd_grid(const int *matrix, int rows, int cols, int in_stride,
                         int block_rows, int block_cols, int *gcd_grid, int out_stride) {
    if (!matrix || !gcd_grid || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (in_stride < cols) {
        return 0;
    }

    int out_cols = (cols + block_cols - 1) / block_cols;
    if (out_stride < out_cols) {
        return 0;
    }

    int out_r = 0;
    int r0 = 0;
    while (r0 < rows) {
        int out_c = 0;
        int c0 = 0;
        while (c0 < cols) {
            int g = 0;
            int r = r0;
            while (r < rows && r < r0 + block_rows) {
                int c = c0;
                while (c < cols && c < c0 + block_cols) {
                    int v = matrix[r * in_stride + c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else if (v != 0) {
                        int a = g;
                        int b = v;
                        while (a != b) {
                            if (a > b) {
                                a -= b;
                            } else {
                                b -= a;
                            }
                        }
                        g = a;
                    }
                    c++;
                }
                r++;
            }

            gcd_grid[out_r * out_stride + out_c] = g;
            out_c++;
            c0 += block_cols;
        }
        out_r++;
        r0 += block_rows;
    }

    return out_r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_gcd_grid(const int *matrix, int rows, int cols, int in_stride, int block_rows, int block_cols, int *gcd_grid, int out_stride)
{
    if (!matrix || !gcd_grid || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (in_stride < cols) {
        return 0;
    }

    int out_cols = (cols + block_cols - 1) / block_cols;
    if (out_stride < out_cols) {
        return 0;
    }

    int out_r = 0;
    for (int r0 = 0; r0 < rows; r0 += block_rows, out_r++) {
        int r_limit = r0 + block_rows;
        if (r_limit > rows) {
            r_limit = rows;
        }

        int out_c = 0;
        for (int c0 = 0; c0 < cols; c0 += block_cols, out_c++) {
            int c_limit = c0 + block_cols;
            if (c_limit > cols) {
                c_limit = cols;
            }

            int g = 0;
            for (int r = r0; r < r_limit; r++) {
                const int *row_ptr = matrix + r * in_stride + c0;
                int c = 0;
                int remaining = c_limit - c0;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                    vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                    v = __riscv_vxor_vv_i32m1(v, sign, vl);
                    v = __riscv_vsub_vv_i32m1(v, sign, vl);

                    size_t cur_vl = vl;
                    vint32m1_t acc = v;
                    while (cur_vl > 1) {
                        size_t half = (cur_vl + 1) >> 1;
                        vint32m1_t other = __riscv_vslidedown_vx_i32m1(acc, (long)half, cur_vl);

                        vint32m1_t a = acc;
                        vint32m1_t b = other;
                        vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, cur_vl);
                        while (__riscv_vcpop_m_b32(active, cur_vl) != 0) {
                            vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, cur_vl);

                            vint32m1_t diff_a = __riscv_vsub_vv_i32m1(b, a, cur_vl);
                            a = __riscv_vadd_vv_i32m1_m(active, a, diff_a, cur_vl);

                            vint32m1_t diff_b = __riscv_vsub_vv_i32m1(rem, b, cur_vl);
                            b = __riscv_vadd_vv_i32m1_m(active, b, diff_b, cur_vl);

                            active = __riscv_vmsne_vx_i32m1_b32(b, 0, cur_vl);
                        }
                        acc = a;
                        cur_vl = half;
                    }

                    int chunk_g = __riscv_vmv_x_s_i32m1_i32(acc);
                    if (chunk_g != 0) {
                        if (g == 0) {
                            g = chunk_g;
                        } else {
                            int a = g;
                            int b = chunk_g;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }

                    remaining -= (int)vl;
                    c += (int)vl;
                }
            }

            gcd_grid[out_r * out_stride + out_c] = g;
        }
    }

    return out_r;
}
