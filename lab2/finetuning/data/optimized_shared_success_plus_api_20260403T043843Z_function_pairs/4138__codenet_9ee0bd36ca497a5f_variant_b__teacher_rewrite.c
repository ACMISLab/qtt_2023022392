/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4138
 * Dataset record id: teacher::codenet_9ee0bd36ca497a5f_variant_b::grounded_direct_v1
 * sample_id: codenet_9ee0bd36ca497a5f_variant_b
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
void block_neighborhood_transform_mod(const int *src, int rows, int cols, int src_stride,
                                      int *dst, int dst_stride, int mod,
                                      int *fac, int *inv, int *finv) {
    if (!src || !dst || !fac || !inv || !finv || rows <= 0 || cols <= 0) {
        return;
    }
    if (src_stride < cols || dst_stride < cols) {
        return;
    }

    if (mod <= 1) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                dst[r * dst_stride + c] = 0;
            }
        }
        return;
    }

    int span = rows + cols + 1;
    fac[0] = 1 % mod;
    finv[0] = 1 % mod;
    inv[0] = 0;
    fac[1] = 1 % mod;
    finv[1] = 1 % mod;
    inv[1] = 1;

    for (int i = 2; i <= span; ++i) {
        fac[i] = (int)((long long)fac[i - 1] * i % mod);
        inv[i] = (int)((mod - (long long)inv[mod % i] * (mod / i) % mod) % mod);
        finv[i] = (int)((long long)finv[i - 1] * inv[i] % mod);
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int nr0 = (r > 0) ? r - 1 : r;
                int nr1 = (r + 1 < rows) ? r + 1 : r;
                int out_base = r * dst_stride;

                for (int c = bc; c < c_end; ++c) {
                    int nc0 = (c > 0) ? c - 1 : c;
                    int nc1 = (c + 1 < cols) ? c + 1 : c;
                    long long acc = 0;

                    for (int nr = nr0; nr <= nr1; ++nr) {
                        const int *row_ptr = src + nr * src_stride;
                        for (int nc = nc0; nc <= nc1; ++nc) {
                            int dr = (nr >= r) ? (nr - r) : (r - nr);
                            int dc = (nc >= c) ? (nc - c) : (c - nc);
                            int w_idx = r + nc + 1 + dr + dc;
                            int w = finv[w_idx];
                            int v = row_ptr[nc] % mod;
                            if (v < 0) {
                                v += mod;
                            }
                            acc += (long long)v * w;
                        }
                    }

                    acc %= mod;
                    dst[out_base + c] = (int)(acc * fac[r + c + 1] % mod);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_transform_mod(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int mod, int *fac, int *inv, int *finv)
{
    if (!src || !dst || !fac || !inv || !finv || rows <= 0 || cols <= 0) {
        return;
    }
    if (src_stride < cols || dst_stride < cols) {
        return;
    }

    if (mod <= 1) {
        for (int r = 0; r < rows; ++r) {
            int *drow = dst + r * dst_stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(drow + c), vzero, vl);
                c += (int)vl;
            }
        }
        return;
    }

    int span = rows + cols + 1;
    fac[0] = 1 % mod;
    finv[0] = 1 % mod;
    inv[0] = 0;
    fac[1] = 1 % mod;
    finv[1] = 1 % mod;
    inv[1] = 1;

    for (int i = 2; i <= span; ++i) {
        fac[i] = (int)((long long)fac[i - 1] * i % mod);
        inv[i] = (int)((mod - (long long)inv[mod % i] * (mod / i) % mod) % mod);
        finv[i] = (int)((long long)finv[i - 1] * inv[i] % mod);
    }

    for (int r = 0; r < rows; ++r) {
        int nr0 = (r > 0) ? (r - 1) : r;
        int nr1 = (r + 1 < rows) ? (r + 1) : r;
        int out_base = r * dst_stride;

        if (cols > 0) {
            int cc = 0;
            int nc0 = 0;
            int nc1 = (cols > 1) ? 1 : 0;
            long long acc = 0;

            for (int nr = nr0; nr <= nr1; ++nr) {
                const int *row_ptr = src + nr * src_stride;
                for (int nc = nc0; nc <= nc1; ++nc) {
                    int dr = (nr >= r) ? (nr - r) : (r - nr);
                    int dc = (nc >= cc) ? (nc - cc) : (cc - nc);
                    int w_idx = r + nc + 1 + dr + dc;
                    int w = finv[w_idx];
                    int v = row_ptr[nc] % mod;
                    if (v < 0) {
                        v += mod;
                    }
                    acc += (long long)v * w;
                }
            }

            acc %= mod;
            dst[out_base + cc] = (int)(acc * fac[r + cc + 1] % mod);
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t w0_d0 = __riscv_vle32_v_i32m1((const int32_t *)(finv + (r + c + 1)), vl);
            vint32m1_t w1_d0 = __riscv_vle32_v_i32m1((const int32_t *)(finv + (r + c + 3)), vl);
            vint32m1_t w0_d1 = __riscv_vle32_v_i32m1((const int32_t *)(finv + (r + c + 2)), vl);
            vint32m1_t w1_d1 = __riscv_vle32_v_i32m1((const int32_t *)(finv + (r + c + 4)), vl);
            vint32m1_t facv = __riscv_vle32_v_i32m1((const int32_t *)(fac + (r + c + 1)), vl);

            vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vl);

            {
                const int *row_ptr = src + r * src_stride;

                vint32m1_t vL = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c - 1)), vl);
                vL = __riscv_vrem_vx_i32m1(vL, mod, vl);
                vbool32_t mnegL = __riscv_vmslt_vx_i32m1_b32(vL, 0, vl);
                vL = __riscv_vadd_vx_i32m1_m(mnegL, vL, mod, vl);

                vint32m1_t vC = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vC = __riscv_vrem_vx_i32m1(vC, mod, vl);
                vbool32_t mnegC = __riscv_vmslt_vx_i32m1_b32(vC, 0, vl);
                vC = __riscv_vadd_vx_i32m1_m(mnegC, vC, mod, vl);

                vint32m1_t vR = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c + 1)), vl);
                vR = __riscv_vrem_vx_i32m1(vR, mod, vl);
                vbool32_t mnegR = __riscv_vmslt_vx_i32m1_b32(vR, 0, vl);
                vR = __riscv_vadd_vx_i32m1_m(mnegR, vR, mod, vl);

                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vL, w0_d0, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vC, w0_d0, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vR, w1_d0, vl), vl);
            }

            if (nr0 != r) {
                const int *row_ptr = src + nr0 * src_stride;

                vint32m1_t vL = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c - 1)), vl);
                vL = __riscv_vrem_vx_i32m1(vL, mod, vl);
                vbool32_t mnegL = __riscv_vmslt_vx_i32m1_b32(vL, 0, vl);
                vL = __riscv_vadd_vx_i32m1_m(mnegL, vL, mod, vl);

                vint32m1_t vC = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vC = __riscv_vrem_vx_i32m1(vC, mod, vl);
                vbool32_t mnegC = __riscv_vmslt_vx_i32m1_b32(vC, 0, vl);
                vC = __riscv_vadd_vx_i32m1_m(mnegC, vC, mod, vl);

                vint32m1_t vR = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c + 1)), vl);
                vR = __riscv_vrem_vx_i32m1(vR, mod, vl);
                vbool32_t mnegR = __riscv_vmslt_vx_i32m1_b32(vR, 0, vl);
                vR = __riscv_vadd_vx_i32m1_m(mnegR, vR, mod, vl);

                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vL, w0_d1, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vC, w0_d1, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vR, w1_d1, vl), vl);
            }

            if (nr1 != r) {
                const int *row_ptr = src + nr1 * src_stride;

                vint32m1_t vL = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c - 1)), vl);
                vL = __riscv_vrem_vx_i32m1(vL, mod, vl);
                vbool32_t mnegL = __riscv_vmslt_vx_i32m1_b32(vL, 0, vl);
                vL = __riscv_vadd_vx_i32m1_m(mnegL, vL, mod, vl);

                vint32m1_t vC = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vC = __riscv_vrem_vx_i32m1(vC, mod, vl);
                vbool32_t mnegC = __riscv_vmslt_vx_i32m1_b32(vC, 0, vl);
                vC = __riscv_vadd_vx_i32m1_m(mnegC, vC, mod, vl);

                vint32m1_t vR = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (c + 1)), vl);
                vR = __riscv_vrem_vx_i32m1(vR, mod, vl);
                vbool32_t mnegR = __riscv_vmslt_vx_i32m1_b32(vR, 0, vl);
                vR = __riscv_vadd_vx_i32m1_m(mnegR, vR, mod, vl);

                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vL, w0_d1, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vC, w0_d1, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vv_i64m2(vR, w1_d1, vl), vl);
            }

            vint64m2_t acc_mod = __riscv_vrem_vx_i64m2(acc, (int64_t)mod, vl);
            vint32m1_t acc32 = __riscv_vnclip_wx_i32m1(acc_mod, 0, 0, vl);
            vint64m2_t prod = __riscv_vwmul_vv_i64m2(acc32, facv, vl);
            vint64m2_t res_mod = __riscv_vrem_vx_i64m2(prod, (int64_t)mod, vl);
            vint32m1_t outv = __riscv_vnclip_wx_i32m1(res_mod, 0, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + out_base + c), outv, vl);

            c += (int)vl;
        }

        if (cols > 1) {
            int cc = cols - 1;
            int nc0 = cc - 1;
            int nc1 = cc;
            long long acc = 0;

            for (int nr = nr0; nr <= nr1; ++nr) {
                const int *row_ptr = src + nr * src_stride;
                for (int nc = nc0; nc <= nc1; ++nc) {
                    int dr = (nr >= r) ? (nr - r) : (r - nr);
                    int dc = (nc >= cc) ? (nc - cc) : (cc - nc);
                    int w_idx = r + nc + 1 + dr + dc;
                    int w = finv[w_idx];
                    int v = row_ptr[nc] % mod;
                    if (v < 0) {
                        v += mod;
                    }
                    acc += (long long)v * w;
                }
            }

            acc %= mod;
            dst[out_base + cc] = (int)(acc * fac[r + cc + 1] % mod);
        }
    }
}
