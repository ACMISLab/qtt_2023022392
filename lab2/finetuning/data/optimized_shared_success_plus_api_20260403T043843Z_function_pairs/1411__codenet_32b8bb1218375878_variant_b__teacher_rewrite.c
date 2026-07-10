/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1411
 * Dataset record id: teacher::codenet_32b8bb1218375878_variant_b::grounded_direct_v1
 * sample_id: codenet_32b8bb1218375878_variant_b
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
int block_gcd_normalize(const int *src, int rows, int cols, int block_rows, int block_cols, int *dst) {
    int br, bc;

    if (!src || !dst || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return -1;
    }

    br = 0;
    while (br < rows) {
        bc = 0;
        while (bc < cols) {
            int r_limit = br + block_rows;
            int c_limit = bc + block_cols;
            int r = br;
            int g = 0;

            if (r_limit > rows) {
                r_limit = rows;
            }
            if (c_limit > cols) {
                c_limit = cols;
            }

            while (r < r_limit) {
                int c = bc;
                while (c < c_limit) {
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
            while (r < r_limit) {
                int c = bc;
                while (c < c_limit) {
                    dst[r * cols + c] = src[r * cols + c] / g;
                    c++;
                }
                r++;
            }

            bc += block_cols;
        }
        br += block_rows;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_gcd_normalize(const int *src, int rows, int cols, int block_rows, int block_cols, int *dst)
{
    int br, bc;

    if (!src || !dst || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return -1;
    }

    br = 0;
    while (br < rows) {
        bc = 0;
        while (bc < cols) {
            int r_limit = br + block_rows;
            int c_limit = bc + block_cols;
            int r = br;
            int g = 0;

            if (r_limit > rows) r_limit = rows;
            if (c_limit > cols) c_limit = cols;

            while (r < r_limit) {
                int c = bc;
                while (c < c_limit) {
                    int v = src[r * cols + c];
                    if (v < 0) v = -v;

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

            if (g == 0) g = 1;
            const int32_t g32 = (int32_t)g;

            r = br;
            while (r < r_limit) {
                const int32_t *srow = (const int32_t *)(src + r * cols + bc);
                int32_t *drow = (int32_t *)(dst + r * cols + bc);

                int rem = c_limit - bc;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t vs = __riscv_vle32_v_i32m1(srow, vl);
                    vint32m1_t vq = __riscv_vdiv_vx_i32m1(vs, g32, vl);
                    __riscv_vse32_v_i32m1(drow, vq, vl);
                    srow += (ptrdiff_t)vl;
                    drow += (ptrdiff_t)vl;
                    rem -= (int)vl;
                }
                r++;
            }

            bc += block_cols;
        }
        br += block_rows;
    }

    return 0;
}
