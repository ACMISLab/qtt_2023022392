/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2169
 * Dataset record id: teacher::codenet_4eb2eeb2c2663a14_variant_b::grounded_direct_v1
 * sample_id: codenet_4eb2eeb2c2663a14_variant_b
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
int normalize_blocks_by_gcd(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            if (r_end > rows) r_end = rows;
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int g = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = src[r * stride + c];
                    if (v < 0) v = -v;

                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (b != 0) {
                            int rem = a % b;
                            a = b;
                            b = rem;
                        }
                        g = a;
                    }
                    c++;
                }
                r++;
            }

            if (g == 0) g = 1;

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    dst[r * stride + c] = src[r * stride + c] / g;
                    c++;
                }
                r++;
            }

            bc += block_w;
        }
        br += block_h;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_blocks_by_gcd(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            if (r_end > rows) r_end = rows;
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int g = 0;
            int r = br;
            while (r < r_end && g != 1) {
                const int *row_ptr = src + r * stride + bc;
                int count = c_end - bc;
                for (int c = 0; c < count; ++c) {
                    int v = row_ptr[c];
                    if (v < 0) v = -v;

                    if (g == 0) {
                        g = v;
                    } else if (v != 0) {
                        int a = g;
                        int b = v;
                        while (b != 0) {
                            int rem = a % b;
                            a = b;
                            b = rem;
                        }
                        g = a;
                        if (g == 1) break;
                    }
                }
                r++;
            }

            if (g == 0) g = 1;

            r = br;
            while (r < r_end) {
                const int *src_row = src + r * stride + bc;
                int *dst_row = dst + r * stride + bc;
                int count = c_end - bc;
                int i = 0;
                while (i < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src_row + i), vl);
                    vint32m1_t vdst = __riscv_vdiv_vx_i32m1(vsrc, g, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst_row + i), vdst, vl);
                    i += (int)vl;
                }
                r++;
            }

            bc += block_w;
        }
        br += block_h;
    }

    return 0;
}
