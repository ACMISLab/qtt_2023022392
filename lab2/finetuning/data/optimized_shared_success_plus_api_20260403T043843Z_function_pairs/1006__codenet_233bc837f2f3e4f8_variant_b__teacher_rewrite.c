/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1006
 * Dataset record id: teacher::codenet_233bc837f2f3e4f8_variant_b::grounded_direct_v1
 * sample_id: codenet_233bc837f2f3e4f8_variant_b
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
int blockwise_binary_gcd_normalize(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int normalized_blocks = 0;
    int r0 = 0;
    while (r0 < rows) {
        int br = rows - r0;
        if (br > block_h) {
            br = block_h;
        }

        int c0 = 0;
        while (c0 < cols) {
            int bc = cols - c0;
            if (bc > block_w) {
                bc = block_w;
            }

            unsigned int g = 0U;
            int r = 0;
            while (r < br) {
                int c = 0;
                while (c < bc) {
                    int v = src[(r0 + r) * stride + (c0 + c)];
                    unsigned int uv = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;

                    if (uv != 0U) {
                        if (g == 0U) {
                            g = uv;
                        } else {
                            unsigned int a = g;
                            unsigned int b = uv;
                            unsigned int shift = 0U;

                            while (((a | b) & 1U) == 0U) {
                                a >>= 1;
                                b >>= 1;
                                ++shift;
                            }
                            while ((a & 1U) == 0U) {
                                a >>= 1;
                            }
                            do {
                                while ((b & 1U) == 0U) {
                                    b >>= 1;
                                }
                                if (a > b) {
                                    unsigned int t = a;
                                    a = b;
                                    b = t;
                                }
                                b -= a;
                            } while (b != 0U);

                            g = a << shift;
                        }
                    }
                    ++c;
                }
                ++r;
            }

            r = 0;
            while (r < br) {
                int c = 0;
                while (c < bc) {
                    int idx = (r0 + r) * stride + (c0 + c);
                    int v = src[idx];

                    if (g > 1U) {
                        if (v < 0) {
                            dst[idx] = -(int)((unsigned int)(-(long long)v) / g);
                        } else {
                            dst[idx] = (int)((unsigned int)v / g);
                        }
                    } else {
                        dst[idx] = v;
                    }
                    ++c;
                }
                ++r;
            }

            if (g > 1U) {
                ++normalized_blocks;
            }
            c0 += bc;
        }

        r0 += br;
    }

    return normalized_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_binary_gcd_normalize(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int normalized_blocks = 0;
    int r0 = 0;
    while (r0 < rows) {
        int br = rows - r0;
        if (br > block_h) {
            br = block_h;
        }

        int c0 = 0;
        while (c0 < cols) {
            int bc = cols - c0;
            if (bc > block_w) {
                bc = block_w;
            }

            unsigned int g = 0U;
            for (int r = 0; r < br && g != 1U; ++r) {
                const int *row_ptr = src + (r0 + r) * stride + c0;
                for (int c = 0; c < bc; ++c) {
                    int v = row_ptr[c];
                    unsigned int uv = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (uv == 0U) {
                        continue;
                    }
                    if (g == 0U) {
                        g = uv;
                        if (g == 1U) {
                            break;
                        }
                        continue;
                    }

                    unsigned int a = g;
                    unsigned int b = uv;
                    unsigned int shift = 0U;
                    while (((a | b) & 1U) == 0U) {
                        a >>= 1;
                        b >>= 1;
                        ++shift;
                    }
                    while ((a & 1U) == 0U) {
                        a >>= 1;
                    }
                    do {
                        while ((b & 1U) == 0U) {
                            b >>= 1;
                        }
                        if (a > b) {
                            unsigned int t = a;
                            a = b;
                            b = t;
                        }
                        b -= a;
                    } while (b != 0U);
                    g = a << shift;
                    if (g == 1U) {
                        break;
                    }
                }
            }

            for (int r = 0; r < br; ++r) {
                const int *src_row = src + (r0 + r) * stride + c0;
                int *dst_row = dst + (r0 + r) * stride + c0;

                if (g <= 1U) {
                    int c = 0;
                    while (c < bc) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(bc - c));
                        vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_row + c, vl);
                        __riscv_vse32_v_i32m1(dst_row + c, vsrc, vl);
                        c += (int)vl;
                    }
                } else if ((g & (g - 1U)) == 0U) {
                    unsigned int sh = (unsigned int)__builtin_ctz(g);
                    int c = 0;
                    while (c < bc) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(bc - c));
                        vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_row + c, vl);
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vsrc, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(vsrc, vl);
                        vint32m1_t vabs_s = __riscv_vmerge_vvm_i32m1(vsrc, vneg, mneg, vl);
                        vuint32m1_t vabs_u = __riscv_vreinterpret_v_i32m1_u32m1(vabs_s);
                        vuint32m1_t vmag_u = __riscv_vsrl_vx_u32m1(vabs_u, sh, vl);
                        vint32m1_t vmag_s = __riscv_vreinterpret_v_u32m1_i32m1(vmag_u);
                        vint32m1_t vmag_neg = __riscv_vneg_v_i32m1(vmag_s, vl);
                        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vmag_s, vmag_neg, mneg, vl);
                        __riscv_vse32_v_i32m1(dst_row + c, vout, vl);
                        c += (int)vl;
                    }
                } else {
                    for (int c = 0; c < bc; ++c) {
                        int v = src_row[c];
                        if (v < 0) {
                            dst_row[c] = -(int)((unsigned int)(-(long long)v) / g);
                        } else {
                            dst_row[c] = (int)((unsigned int)v / g);
                        }
                    }
                }
            }

            if (g > 1U) {
                ++normalized_blocks;
            }
            c0 += bc;
        }

        r0 += br;
    }

    return normalized_blocks;
}
