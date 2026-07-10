/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3579
 * Dataset record id: teacher::codenet_8930274dc975cb9e_variant_b::grounded_direct_v1
 * sample_id: codenet_8930274dc975cb9e_variant_b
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
int normalize_blocks_by_gcd(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    int br;
    int processed;

    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    br = 0;
    processed = 0;
    while (br < rows) {
        int bc = 0;
        int bh = block_h;
        if (br + bh > rows) {
            bh = rows - br;
        }

        while (bc < cols) {
            int bw = block_w;
            int i = 0;
            int g = 0;

            if (bc + bw > cols) {
                bw = cols - bc;
            }

            while (i < bh) {
                int j = 0;
                while (j < bw) {
                    int idx = (br + i) * cols + (bc + j);
                    int v = src[idx];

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
                    j++;
                }
                i++;
            }

            i = 0;
            while (i < bh) {
                int j = 0;
                while (j < bw) {
                    int idx = (br + i) * cols + (bc + j);
                    if (g > 1) {
                        dst[idx] = src[idx] / g;
                    } else {
                        dst[idx] = src[idx];
                    }
                    j++;
                }
                i++;
            }

            processed++;
            bc += block_w;
        }

        br += block_h;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_blocks_by_gcd(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    int br;
    int processed;

    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    br = 0;
    processed = 0;
    while (br < rows) {
        int bc = 0;
        int bh = block_h;
        if (br + bh > rows) {
            bh = rows - br;
        }

        while (bc < cols) {
            int bw = block_w;
            int i = 0;
            int g = 0;

            if (bc + bw > cols) {
                bw = cols - bc;
            }

            while (i < bh) {
                int j = 0;
                while (j < bw) {
                    int idx = (br + i) * cols + (bc + j);
                    int v = src[idx];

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
                    j++;
                }
                i++;
            }

            i = 0;
            while (i < bh) {
                int base = (br + i) * cols + bc;
                const int *srow = src + base;
                int *drow = dst + base;

                int j = 0;
                if (g > 1) {
                    while (j < bw) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(bw - j));
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(srow + j), vl);
                        v = __riscv_vdiv_vx_i32m1(v, g, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(drow + j), v, vl);
                        j += (int)vl;
                    }
                } else {
                    while (j < bw) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(bw - j));
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(srow + j), vl);
                        __riscv_vse32_v_i32m1((int32_t *)(drow + j), v, vl);
                        j += (int)vl;
                    }
                }

                i++;
            }

            processed++;
            bc += block_w;
        }

        br += block_h;
    }

    return processed;
}
