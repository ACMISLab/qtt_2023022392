/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3246
 * Dataset record id: teacher::codenet_7ad77d6e9b6036d3_variant_b::grounded_direct_v1
 * sample_id: codenet_7ad77d6e9b6036d3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int block_centered_gcd_transform(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int blocks = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            if (r_end > rows) {
                r_end = rows;
            }
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long sum = 0;
            long long g = 0;

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = src[r * stride + c];
                    sum += (long long)v;

                    long long x = (long long)v;
                    if (x < 0) {
                        x = -x;
                    }
                    if (x > 0) {
                        if (g == 0) {
                            g = x;
                        } else {
                            long long a = g;
                            long long b = x;
                            while (b > 0) {
                                long long rem = a % b;
                                a = b;
                                b = rem;
                            }
                            g = a;
                        }
                    }
                    c++;
                }
                r++;
            }

            int area = (r_end - br) * (c_end - bc);
            long long avg = area > 0 ? (sum / area) : 0;
            long long scale = g > 0 ? g : 1;

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * stride + c;
                    dst[idx] = (int)(((long long)src[idx] - avg) / scale);
                    c++;
                }
                r++;
            }

            blocks++;
            bc += block_w;
        }
        br += block_h;
    }

    return blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_centered_gcd_transform(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int blocks = 0;
    int br = 0;

    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            if (r_end > rows) {
                r_end = rows;
            }
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long sum = 0;
            long long g = 0;

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = src[r * stride + c];
                    sum += (long long)v;

                    long long x = (long long)v;
                    if (x < 0) {
                        x = -x;
                    }
                    if (x > 0) {
                        if (g == 0) {
                            g = x;
                        } else {
                            long long a = g;
                            long long b = x;
                            while (b > 0) {
                                long long rem = a % b;
                                a = b;
                                b = rem;
                            }
                            g = a;
                        }
                    }
                    c++;
                }
                r++;
            }

            int area = (r_end - br) * (c_end - bc);
            long long avg = area > 0 ? (sum / area) : 0;
            long long scale = g > 0 ? g : 1;

            r = br;
            while (r < r_end) {
                const int *src_row = src + r * stride + bc;
                int *dst_row = dst + r * stride + bc;
                int remaining = c_end - bc;
                int off = 0;
                while (off < remaining) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - off));
                    vint32m1_t vin = __riscv_vle32_v_i32m1(src_row + off, vl);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vin, vl);
                    v64 = __riscv_vsub_vx_i64m2(v64, (long long)avg, vl);
                    v64 = __riscv_vdiv_vx_i64m2(v64, (long long)scale, vl);
                    vint32m1_t vout = __riscv_vnsra_wx_i32m1(v64, 0, vl);
                    __riscv_vse32_v_i32m1(dst_row + off, vout, vl);
                    off += (int)vl;
                }
                r++;
            }

            blocks++;
            bc += block_w;
        }
        br += block_h;
    }

    return blocks;
}
