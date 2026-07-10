/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1950
 * Dataset record id: teacher::codenet_46844bbee42f5997_variant_b::grounded_direct_v1
 * sample_id: codenet_46844bbee42f5997_variant_b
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
int blockwise_gcd_scale(const int *src, int rows, int cols, int block_h, int block_w, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int g = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = src[r * cols + c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int a = g;
                            int b = v;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g == 0) {
                g = 1;
            }

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * cols + c;
                    dst[idx] = src[idx] / g;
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
int blockwise_gcd_scale(const int *src, int rows, int cols, int block_h, int block_w, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int g = 0;
            for (int r = br; r < r_end; ++r) {
                const int *sp = src + r * cols + bc;
                for (int c = bc; c < c_end; ++c) {
                    int v = sp[c - bc];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int a = g;
                            int b = v;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                        if (g == 1) {
                            break;
                        }
                    }
                }
                if (g == 1) {
                    break;
                }
            }

            if (g == 0) {
                g = 1;
            }

            for (int r = br; r < r_end; ++r) {
                const int32_t *sp = (const int32_t *)(src + r * cols + bc);
                int32_t *dp = (int32_t *)(dst + r * cols + bc);
                int remaining = c_end - bc;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vin = __riscv_vle32_v_i32m1(sp, vl);
                    if (g != 1) {
                        vin = __riscv_vdiv_vx_i32m1(vin, g, vl);
                    }
                    __riscv_vse32_v_i32m1(dp, vin, vl);
                    sp += vl;
                    dp += vl;
                    remaining -= (int)vl;
                }
            }

            bc += block_w;
        }

        br += block_h;
    }

    return 0;
}
