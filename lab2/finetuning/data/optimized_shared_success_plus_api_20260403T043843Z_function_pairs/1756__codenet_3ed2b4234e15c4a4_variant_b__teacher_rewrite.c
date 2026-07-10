/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1756
 * Dataset record id: teacher::codenet_3ed2b4234e15c4a4_variant_b::grounded_direct_v1
 * sample_id: codenet_3ed2b4234e15c4a4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
void matrix_power_blocked_mod(const int *src, int *dst, int n, unsigned int power, int mod) {
    if (!src || !dst || n <= 0 || mod <= 0) {
        return;
    }

    int base[n][n];
    int acc[n][n];
    int tmp[n][n];
    int i = 0;
    while (i < n) {
        int j = 0;
        while (j < n) {
            int v = src[i * n + j] % mod;
            if (v < 0) v += mod;
            base[i][j] = v;
            acc[i][j] = (i == j) ? (1 % mod) : 0;
            j++;
        }
        i++;
    }

    const int block = 4;
    while (power > 0u) {
        if ((power & 1u) != 0u) {
            int bi = 0;
            while (bi < n) {
                int bj = 0;
                while (bj < n) {
                    int ii = bi;
                    while (ii < bi + block && ii < n) {
                        int jj = bj;
                        while (jj < bj + block && jj < n) {
                            tmp[ii][jj] = 0;
                            jj++;
                        }
                        ii++;
                    }
                    bj += block;
                }
                bi += block;
            }

            bi = 0;
            while (bi < n) {
                int bk = 0;
                while (bk < n) {
                    int bj = 0;
                    while (bj < n) {
                        int ii = bi;
                        while (ii < bi + block && ii < n) {
                            int kk = bk;
                            while (kk < bk + block && kk < n) {
                                long long left = acc[ii][kk];
                                int jj = bj;
                                while (jj < bj + block && jj < n) {
                                    long long t = tmp[ii][jj] + left * (long long)base[kk][jj];
                                    t %= mod;
                                    if (t < 0) t += mod;
                                    tmp[ii][jj] = (int)t;
                                    jj++;
                                }
                                kk++;
                            }
                            ii++;
                        }
                        bj += block;
                    }
                    bk += block;
                }
                bi += block;
            }

            i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    acc[i][j] = tmp[i][j];
                    j++;
                }
                i++;
            }
        }

        int bi = 0;
        while (bi < n) {
            int bj = 0;
            while (bj < n) {
                int ii = bi;
                while (ii < bi + block && ii < n) {
                    int jj = bj;
                    while (jj < bj + block && jj < n) {
                        tmp[ii][jj] = 0;
                        jj++;
                    }
                    ii++;
                }
                bj += block;
            }
            bi += block;
        }

        bi = 0;
        while (bi < n) {
            int bk = 0;
            while (bk < n) {
                int bj = 0;
                while (bj < n) {
                    int ii = bi;
                    while (ii < bi + block && ii < n) {
                        int kk = bk;
                        while (kk < bk + block && kk < n) {
                            long long left = base[ii][kk];
                            int jj = bj;
                            while (jj < bj + block && jj < n) {
                                long long t = tmp[ii][jj] + left * (long long)base[kk][jj];
                                t %= mod;
                                if (t < 0) t += mod;
                                tmp[ii][jj] = (int)t;
                                jj++;
                            }
                            kk++;
                        }
                        ii++;
                    }
                    bj += block;
                }
                bk += block;
            }
            bi += block;
        }

        i = 0;
        while (i < n) {
            int j = 0;
            while (j < n) {
                base[i][j] = tmp[i][j];
                j++;
            }
            i++;
        }

        power >>= 1u;
    }

    i = 0;
    while (i < n) {
        int j = 0;
        while (j < n) {
            dst[i * n + j] = acc[i][j];
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_blocked_mod(const int *src, int *dst, int n, unsigned int power, int mod)
{
    if (!src || !dst || n <= 0 || mod <= 0) {
        return;
    }

    int total = n * n;
    int base[total];
    int acc[total];
    int tmp[total];

    for (int p = 0; p < total; ++p) {
        int v = src[p] % mod;
        if (v < 0) v += mod;
        base[p] = v;
    }

    for (int p = 0; p < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(acc + p, vzero, vl);
        p += (int)vl;
    }

    {
        int one = 1 % mod;
        for (int i = 0; i < n; ++i) {
            acc[i * n + i] = one;
        }
    }

    while (power > 0u) {
        const long mod_l = (long)mod;
        if ((power & 1u) != 0u) {
            for (int p = 0; p < total; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(tmp + p, vzero, vl);
                p += (int)vl;
            }

            for (int i = 0; i < n; ++i) {
                int row_i = i * n;
                for (int k = 0; k < n; ++k) {
                    int left = acc[row_i + k];
                    if (left == 0) continue;

                    const int *brow = base + k * n;
                    int *trow = tmp + row_i;

                    for (int j = 0; j < n; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                        vint32m1_t vb = __riscv_vle32_v_i32m1(brow + j, vl);
                        vint32m1_t vt = __riscv_vle32_v_i32m1(trow + j, vl);
                        vint64m2_t prod = __riscv_vwmul_vx_i64m2(vb, (long)left, vl);
                        vint64m2_t t64 = __riscv_vsext_vf2_i64m2(vt, vl);
                        t64 = __riscv_vadd_vv_i64m2(t64, prod, vl);
                        t64 = __riscv_vrem_vx_i64m2(t64, mod_l, vl);
                        vint32m1_t vs = __riscv_vnclip_wx_i32m1(t64, 0, 0, vl);
                        __riscv_vse32_v_i32m1(trow + j, vs, vl);

                        j += (int)vl;
                    }
                }
            }

            for (int p = 0; p < total; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
                vint32m1_t v = __riscv_vle32_v_i32m1(tmp + p, vl);
                __riscv_vse32_v_i32m1(acc + p, v, vl);
                p += (int)vl;
            }
        }

        for (int p = 0; p < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(tmp + p, vzero, vl);
            p += (int)vl;
        }

        for (int i = 0; i < n; ++i) {
            int row_i = i * n;
            for (int k = 0; k < n; ++k) {
                int left = base[row_i + k];
                if (left == 0) continue;

                const int *brow = base + k * n;
                int *trow = tmp + row_i;

                for (int j = 0; j < n; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint32m1_t vb = __riscv_vle32_v_i32m1(brow + j, vl);
                    vint32m1_t vt = __riscv_vle32_v_i32m1(trow + j, vl);
                    vint64m2_t prod = __riscv_vwmul_vx_i64m2(vb, (long)left, vl);
                    vint64m2_t t64 = __riscv_vsext_vf2_i64m2(vt, vl);
                    t64 = __riscv_vadd_vv_i64m2(t64, prod, vl);
                    t64 = __riscv_vrem_vx_i64m2(t64, mod_l, vl);
                    vint32m1_t vs = __riscv_vnclip_wx_i32m1(t64, 0, 0, vl);
                    __riscv_vse32_v_i32m1(trow + j, vs, vl);

                    j += (int)vl;
                }
            }
        }

        for (int p = 0; p < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
            vint32m1_t v = __riscv_vle32_v_i32m1(tmp + p, vl);
            __riscv_vse32_v_i32m1(base + p, v, vl);
            p += (int)vl;
        }

        power >>= 1u;
    }

    for (int p = 0; p < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
        vint32m1_t v = __riscv_vle32_v_i32m1(acc + p, vl);
        __riscv_vse32_v_i32m1(dst + p, v, vl);
        p += (int)vl;
    }
}
