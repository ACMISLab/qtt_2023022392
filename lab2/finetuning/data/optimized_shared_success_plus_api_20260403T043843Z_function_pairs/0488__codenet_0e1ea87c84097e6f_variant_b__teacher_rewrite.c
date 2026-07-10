/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0488
 * Dataset record id: teacher::codenet_0e1ea87c84097e6f_variant_b::grounded_direct_v1
 * sample_id: codenet_0e1ea87c84097e6f_variant_b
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
int modular_stencil_balance(const int *src, int *dst, int rows, int cols, int mod) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || mod <= 1) {
        return 0;
    }

    int invertible_cells = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = src[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            dst[idx] = v;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            long long neighborhood =
                (long long)src[(r - 1) * cols + c] +
                (long long)src[(r + 1) * cols + c] +
                (long long)src[r * cols + (c - 1)] +
                (long long)src[r * cols + (c + 1)] +
                2LL * (long long)src[idx];

            long long residue = neighborhood % mod;
            if (residue < 0) {
                residue += mod;
            }

            long long a = src[idx] % mod;
            if (a < 0) {
                a += mod;
            }

            if (a == 0) {
                dst[idx] = 0;
                continue;
            }

            long long b = mod;
            long long u0 = 1;
            long long u1 = 0;

            while (b != 0) {
                long long q = a / b;
                long long t = a - q * b;
                a = b;
                b = t;

                t = u0 - q * u1;
                u0 = u1;
                u1 = t;
            }

            if (a == 1) {
                long long inv = u0 % mod;
                if (inv < 0) {
                    inv += mod;
                }
                dst[idx] = (int)((residue * inv) % mod);
                ++invertible_cells;
            } else {
                dst[idx] = (int)residue;
            }
        }
    }

    return invertible_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int modular_stencil_balance(const int *src, int *dst, int rows, int cols, int mod)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || mod <= 1) {
        return 0;
    }

    int invertible_cells = 0;

    for (int r = 0; r < rows; ++r) {
        const int *srow = src + r * cols;
        int *drow = dst + r * cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1(srow + c, vl);
            vint32m1_t vmod = __riscv_vrem_vx_i32m1(vsrc, mod, vl);
            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vmod, 0, vl);
            vint32m1_t vadj = __riscv_vadd_vx_i32m1(vmod, mod, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vmod, vadj, neg, vl);
            __riscv_vse32_v_i32m1(drow + c, vout, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            long long neighborhood =
                (long long)src[(r - 1) * cols + c] +
                (long long)src[(r + 1) * cols + c] +
                (long long)src[r * cols + (c - 1)] +
                (long long)src[r * cols + (c + 1)] +
                2LL * (long long)src[idx];

            long long residue = neighborhood % mod;
            if (residue < 0) {
                residue += mod;
            }

            long long a = src[idx] % mod;
            if (a < 0) {
                a += mod;
            }

            if (a == 0) {
                dst[idx] = 0;
                continue;
            }

            long long b = mod;
            long long u0 = 1;
            long long u1 = 0;

            while (b != 0) {
                long long q = a / b;
                long long t = a - q * b;
                a = b;
                b = t;

                t = u0 - q * u1;
                u0 = u1;
                u1 = t;
            }

            if (a == 1) {
                long long inv = u0 % mod;
                if (inv < 0) {
                    inv += mod;
                }
                dst[idx] = (int)((residue * inv) % mod);
                ++invertible_cells;
            } else {
                dst[idx] = (int)residue;
            }
        }
    }

    return invertible_cells;
}
