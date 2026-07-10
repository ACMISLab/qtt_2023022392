/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4653
 * Dataset record id: teacher::codenet_b418d8dcf49b8853_variant_b::grounded_direct_v1
 * sample_id: codenet_b418d8dcf49b8853_variant_b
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
int binomial_block_smooth_2d(const int *src, int *dst, int rows, int cols, int stride, int radius, int mod) {
    int coeff[33];
    int i, j, r, c, br, bc, dy, dx;
    int n;
    long long checksum = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || radius < 1 || radius > 16) {
        return -1;
    }

    n = radius * 2;
    for (i = 0; i <= n; ++i) {
        coeff[i] = 0;
    }

    coeff[0] = 1;
    for (i = 1; i <= n; ++i) {
        coeff[i] = 1;
        for (j = i - 1; j > 0; --j) {
            long long v = (long long)coeff[j] + coeff[j - 1];
            coeff[j] = (mod > 1) ? (int)(v % mod) : (int)v;
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r < radius || r >= rows - radius || c < radius || c >= cols - radius) {
                int idx = r * stride + c;
                dst[idx] = src[idx];
                checksum += dst[idx];
            }
        }
    }

    for (br = radius; br < rows - radius; br += 4) {
        int r_end = br + 4;
        if (r_end > rows - radius) {
            r_end = rows - radius;
        }

        for (bc = radius; bc < cols - radius; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols - radius) {
                c_end = cols - radius;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    long long acc = 0;
                    long long wsum = 0;

                    for (dy = 0; dy <= n; ++dy) {
                        int rr = r + dy - radius;
                        const int *row_ptr = src + rr * stride + (c - radius);
                        long long wy = coeff[dy];

                        for (dx = 0; dx <= n; ++dx) {
                            long long w = wy * coeff[dx];
                            acc += w * row_ptr[dx];
                            wsum += w;
                        }
                    }

                    if (mod > 1) {
                        long long v = acc % mod;
                        if (v < 0) {
                            v += mod;
                        }
                        dst[r * stride + c] = (int)v;
                    } else if (wsum != 0) {
                        if (acc >= 0) {
                            dst[r * stride + c] = (int)((acc + wsum / 2) / wsum);
                        } else {
                            dst[r * stride + c] = (int)((acc - wsum / 2) / wsum);
                        }
                    } else {
                        dst[r * stride + c] = 0;
                    }

                    checksum += dst[r * stride + c];
                }
            }
        }
    }

    if (mod > 1) {
        checksum %= mod;
        if (checksum < 0) {
            checksum += mod;
        }
    }

    return (int)checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int binomial_block_smooth_2d(const int *src, int *dst, int rows, int cols, int stride, int radius, int mod)
{
    int coeff[33];
    int i, j, r, c, dy, dx;
    int n;
    long long checksum = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || radius < 1 || radius > 16) {
        return -1;
    }

    n = radius * 2;
    for (i = 0; i <= n; ++i) {
        coeff[i] = 0;
    }

    coeff[0] = 1;
    for (i = 1; i <= n; ++i) {
        coeff[i] = 1;
        for (j = i - 1; j > 0; --j) {
            long long v = (long long)coeff[j] + (long long)coeff[j - 1];
            coeff[j] = (mod > 1) ? (int)(v % mod) : (int)v;
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r < radius || r >= rows - radius || c < radius || c >= cols - radius) {
                ptrdiff_t idx = (ptrdiff_t)r * (ptrdiff_t)stride + (ptrdiff_t)c;
                dst[idx] = src[idx];
                checksum += (long long)dst[idx];
            }
        }
    }

    long long wsum = 0;
    long long half = 0;
    long long neg_adj = 0;
    if (mod <= 1) {
        for (dy = 0; dy <= n; ++dy) {
            long long wy = (long long)coeff[dy];
            for (dx = 0; dx <= n; ++dx) {
                long long w = wy * (long long)coeff[dx];
                wsum += w;
            }
        }
        half = wsum / 2;
        neg_adj = -2 * half;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vcheck = __riscv_vmv_v_x_i64m2(0, vlmax);

    const int r_start = radius;
    const int r_end = rows - radius;
    const int c_start = radius;
    const int c_end = cols - radius;

    for (r = r_start; r < r_end; ++r) {
        int out_c = c_start;
        int *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)stride;

        while (out_c < c_end) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - out_c));
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

            for (dy = 0; dy <= n; ++dy) {
                const int wy32 = coeff[dy];
                if (wy32 == 0) {
                    continue;
                }

                const int rr = r + dy - radius;
                const int *row_base =
                    src + (ptrdiff_t)rr * (ptrdiff_t)stride + (ptrdiff_t)(out_c - radius);

                vint64m2_t hx = __riscv_vmv_v_x_i64m2(0, vl);
                for (dx = 0; dx <= n; ++dx) {
                    const int wx32 = coeff[dx];
                    if (wx32 == 0) {
                        continue;
                    }

                    const vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(row_base + dx), vl);
                    const vint32m1_t vcoef = __riscv_vmv_v_x_i32m1(wx32, vl);
                    hx = __riscv_vwmacc_vv_i64m2(hx, vsrc, vcoef, vl);
                }

                const vint64m2_t term = __riscv_vmul_vx_i64m2(hx, (int64_t)wy32, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, term, vl);
            }

            vint32m1_t vout;
            if (mod > 1) {
                const int64_t mod64 = (int64_t)mod;
                vint64m2_t vrem = __riscv_vrem_vx_i64m2(vacc, mod64, vl);
                const vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vrem, 0LL, vl);
                vrem = __riscv_vadd_vx_i64m2_m(mneg, vrem, mod64, vl);
                vout = __riscv_vncvt_x_x_w_i32m1(vrem, vl);
            } else if (wsum != 0) {
                vint64m2_t vadj = __riscv_vadd_vx_i64m2(vacc, half, vl);
                const vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vacc, 0LL, vl);
                vadj = __riscv_vadd_vx_i64m2_m(mneg, vadj, neg_adj, vl);
                const vint64m2_t vq = __riscv_vdiv_vx_i64m2(vadj, wsum, vl);
                vout = __riscv_vncvt_x_x_w_i32m1(vq, vl);
            } else {
                vout = __riscv_vmv_v_x_i32m1(0, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst_row + out_c), vout, vl);

            const vint64m2_t vout64 = __riscv_vwadd_vx_i64m2(vout, 0, vl);
            vcheck = __riscv_vadd_vv_i64m2(vcheck, vout64, vl);

            out_c += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vcheck, vzero, vlmax);
    checksum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    if (mod > 1) {
        checksum %= mod;
        if (checksum < 0) {
            checksum += mod;
        }
    }

    return (int)checksum;
}
