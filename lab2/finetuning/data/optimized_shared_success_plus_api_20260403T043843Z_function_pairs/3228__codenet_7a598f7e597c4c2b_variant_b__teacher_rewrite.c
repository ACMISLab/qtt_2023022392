/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3228
 * Dataset record id: teacher::codenet_7a598f7e597c4c2b_variant_b::grounded_direct_v1
 * sample_id: codenet_7a598f7e597c4c2b_variant_b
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
int block_gcd_map(const int *matrix, int rows, int cols, int stride,
                  int block_h, int block_w, int *out_gcd) {
    int br, bc;
    int out_idx = 0;

    if (matrix == 0 || out_gcd == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    br = 0;
    while (br + block_h <= rows) {
        bc = 0;
        while (bc + block_w <= cols) {
            int r = br;
            int g = 0;

            while (r < br + block_h) {
                int c = bc;
                while (c < bc + block_w) {
                    int v = matrix[r * stride + c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        int x = g;
                        int y = v;
                        while (y != 0) {
                            int t = x % y;
                            x = y;
                            y = t;
                        }
                        g = x;
                    }
                    c++;
                }
                r++;
            }

            out_gcd[out_idx] = g;
            out_idx++;
            bc += block_w;
        }
        br += block_h;
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_gcd_map(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int *out_gcd)
{
    int br, bc;
    int out_idx = 0;

    if (matrix == 0 || out_gcd == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    br = 0;
    while (br + block_h <= rows) {
        bc = 0;
        while (bc + block_w <= cols) {
            int g = 0;

            for (int r = br; r < br + block_h && g != 1; ++r) {
                const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)stride + bc;
                int c = 0;
                while (c < block_w && g != 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    const int *ptr = row_ptr + c;

                    if (g > 1) {
                        vint32m1_t vraw = __riscv_vle32_v_i32m1((const int32_t *)ptr, vl);
                        vint32m1_t sign = __riscv_vsra_vx_i32m1(vraw, 31, vl);
                        vint32m1_t xored = __riscv_vxor_vv_i32m1(vraw, sign, vl);
                        vint32m1_t vabs = __riscv_vsub_vv_i32m1(xored, sign, vl);

                        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs, g, vl);
                        vbool32_t mchg = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
                        if (__riscv_vfirst_m_b32(mchg, vl) < 0) {
                            c += (int)vl;
                            continue;
                        }
                    } else if (g == 0) {
                        vint32m1_t vraw = __riscv_vle32_v_i32m1((const int32_t *)ptr, vl);
                        vint32m1_t sign = __riscv_vsra_vx_i32m1(vraw, 31, vl);
                        vint32m1_t xored = __riscv_vxor_vv_i32m1(vraw, sign, vl);
                        vint32m1_t vabs = __riscv_vsub_vv_i32m1(xored, sign, vl);

                        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vl);
                        if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                            c += (int)vl;
                            continue;
                        }
                    }

                    for (size_t t = 0; t < vl; ++t) {
                        int v = ptr[t];
                        if (v < 0) {
                            v = -v;
                        }

                        if (g == 0) {
                            g = v;
                        } else if (v != 0) {
                            int x = g;
                            int y = v;
                            while (y != 0) {
                                int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }

                        if (g == 1) {
                            break;
                        }
                    }

                    c += (int)vl;
                }
            }

            out_gcd[out_idx] = g;
            out_idx++;
            bc += block_w;
        }
        br += block_h;
    }

    return out_idx;
}
