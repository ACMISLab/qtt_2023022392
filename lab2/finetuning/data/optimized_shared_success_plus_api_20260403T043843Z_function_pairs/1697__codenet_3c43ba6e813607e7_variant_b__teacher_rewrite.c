/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1697
 * Dataset record id: teacher::codenet_3c43ba6e813607e7_variant_b::grounded_direct_v1
 * sample_id: codenet_3c43ba6e813607e7_variant_b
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
void matrix_power8_blocked_mod(const int src[8][8], unsigned int exp, int mod, int dst[8][8]) {
    int base[8][8];
    int res[8][8];
    int tmp[8][8];
    int i, j, k, bi, bj, bk;

    if (mod <= 1) {
        i = 0;
        while (i < 8) {
            j = 0;
            while (j < 8) {
                dst[i][j] = 0;
                j++;
            }
            i++;
        }
        return;
    }

    i = 0;
    while (i < 8) {
        j = 0;
        while (j < 8) {
            int v = src[i][j] % mod;
            if (v < 0) v += mod;
            base[i][j] = v;
            res[i][j] = (i == j) ? (1 % mod) : 0;
            j++;
        }
        i++;
    }

    while (exp > 0) {
        if (exp & 1U) {
            i = 0;
            while (i < 8) {
                j = 0;
                while (j < 8) {
                    tmp[i][j] = 0;
                    j++;
                }
                i++;
            }

            bi = 0;
            while (bi < 8) {
                bj = 0;
                while (bj < 8) {
                    bk = 0;
                    while (bk < 8) {
                        i = bi;
                        while (i < bi + 2 && i < 8) {
                            k = bk;
                            while (k < bk + 2 && k < 8) {
                                int rik = res[i][k];
                                j = bj;
                                while (j < bj + 2 && j < 8) {
                                    long long acc = (long long)tmp[i][j] + (long long)rik * (long long)base[k][j];
                                    tmp[i][j] = (int)(acc % mod);
                                    j++;
                                }
                                k++;
                            }
                            i++;
                        }
                        bk += 2;
                    }
                    bj += 2;
                }
                bi += 2;
            }

            i = 0;
            while (i < 8) {
                j = 0;
                while (j < 8) {
                    res[i][j] = tmp[i][j];
                    j++;
                }
                i++;
            }
        }

        i = 0;
        while (i < 8) {
            j = 0;
            while (j < 8) {
                tmp[i][j] = 0;
                j++;
            }
            i++;
        }

        bi = 0;
        while (bi < 8) {
            bj = 0;
            while (bj < 8) {
                bk = 0;
                while (bk < 8) {
                    i = bi;
                    while (i < bi + 2 && i < 8) {
                        k = bk;
                        while (k < bk + 2 && k < 8) {
                            int bik = base[i][k];
                            j = bj;
                            while (j < bj + 2 && j < 8) {
                                long long acc = (long long)tmp[i][j] + (long long)bik * (long long)base[k][j];
                                tmp[i][j] = (int)(acc % mod);
                                j++;
                            }
                            k++;
                        }
                        i++;
                    }
                    bk += 2;
                }
                bj += 2;
            }
            bi += 2;
        }

        i = 0;
        while (i < 8) {
            j = 0;
            while (j < 8) {
                base[i][j] = tmp[i][j];
                j++;
            }
            i++;
        }

        exp >>= 1;
    }

    i = 0;
    while (i < 8) {
        j = 0;
        while (j < 8) {
            dst[i][j] = res[i][j];
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power8_blocked_mod(const int src[8][8], unsigned int exp, int mod, int dst[8][8])
{
    int base[8][8];
    int res[8][8];
    int tmp[8][8];

    if (mod <= 1) {
        for (int i = 0; i < 8; ++i) {
            int col = 0;
            while (col < 8) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst[i] + col), vz, vl);
                col += (int)vl;
            }
        }
        return;
    }

    const uint64_t mod_u = (uint64_t)(unsigned)mod;
    const int one_mod = 1 % mod;

    for (int i = 0; i < 8; ++i) {
        int col = 0;
        while (col < 8) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(res[i] + col), vz, vl);
            col += (int)vl;
        }

        for (int j = 0; j < 8; ++j) {
            int v = src[i][j] % mod;
            if (v < 0) v += mod;
            base[i][j] = v;
        }
        res[i][i] = one_mod;
    }

    while (exp > 0U) {
        if (exp & 1U) {
            for (int i = 0; i < 8; ++i) {
                int col = 0;
                while (col < 8) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(tmp[i] + col), vz, vl);
                    col += (int)vl;
                }
            }

            for (int i = 0; i < 8; ++i) {
                for (int k = 0; k < 8; ++k) {
                    uint32_t rik = (uint32_t)res[i][k];
                    if (rik == 0) continue;

                    int col = 0;
                    while (col < 8) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
                        vint32m1_t vtmp_i = __riscv_vle32_v_i32m1((const int32_t *)(tmp[i] + col), vl);
                        vint32m1_t vb_i = __riscv_vle32_v_i32m1((const int32_t *)(base[k] + col), vl);

                        vuint32m1_t vtmp_u = __riscv_vreinterpret_v_i32m1_u32m1(vtmp_i);
                        vuint32m1_t vb_u = __riscv_vreinterpret_v_i32m1_u32m1(vb_i);

                        vuint64m2_t vtmp64 = __riscv_vwaddu_vx_u64m2(vtmp_u, 0, vl);
                        vuint64m2_t vprod = __riscv_vwmulu_vx_u64m2(vb_u, rik, vl);

                        __riscv_vsetvl_e64m2(vl);
                        vuint64m2_t vacc = __riscv_vadd_vv_u64m2(vtmp64, vprod, vl);
                        vacc = __riscv_vremu_vx_u64m2(vacc, mod_u, vl);
                        vint64m2_t vacc_i = __riscv_vreinterpret_v_u64m2_i64m2(vacc);

                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t vout = __riscv_vnsra_wx_i32m1(vacc_i, 0, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(tmp[i] + col), vout, vl);
                        col += (int)vl;
                    }
                }
            }

            for (int i = 0; i < 8; ++i) {
                int col = 0;
                while (col < 8) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
                    vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(tmp[i] + col), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(res[i] + col), vrow, vl);
                    col += (int)vl;
                }
            }
        }

        for (int i = 0; i < 8; ++i) {
            int col = 0;
            while (col < 8) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(tmp[i] + col), vz, vl);
                col += (int)vl;
            }
        }

        for (int i = 0; i < 8; ++i) {
            for (int k = 0; k < 8; ++k) {
                uint32_t bik = (uint32_t)base[i][k];
                if (bik == 0) continue;

                int col = 0;
                while (col < 8) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
                    vint32m1_t vtmp_i = __riscv_vle32_v_i32m1((const int32_t *)(tmp[i] + col), vl);
                    vint32m1_t vb_i = __riscv_vle32_v_i32m1((const int32_t *)(base[k] + col), vl);

                    vuint32m1_t vtmp_u = __riscv_vreinterpret_v_i32m1_u32m1(vtmp_i);
                    vuint32m1_t vb_u = __riscv_vreinterpret_v_i32m1_u32m1(vb_i);

                    vuint64m2_t vtmp64 = __riscv_vwaddu_vx_u64m2(vtmp_u, 0, vl);
                    vuint64m2_t vprod = __riscv_vwmulu_vx_u64m2(vb_u, bik, vl);

                    __riscv_vsetvl_e64m2(vl);
                    vuint64m2_t vacc = __riscv_vadd_vv_u64m2(vtmp64, vprod, vl);
                    vacc = __riscv_vremu_vx_u64m2(vacc, mod_u, vl);
                    vint64m2_t vacc_i = __riscv_vreinterpret_v_u64m2_i64m2(vacc);

                    __riscv_vsetvl_e32m1(vl);
                    vint32m1_t vout = __riscv_vnsra_wx_i32m1(vacc_i, 0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(tmp[i] + col), vout, vl);
                    col += (int)vl;
                }
            }
        }

        for (int i = 0; i < 8; ++i) {
            int col = 0;
            while (col < 8) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(tmp[i] + col), vl);
                __riscv_vse32_v_i32m1((int32_t *)(base[i] + col), vrow, vl);
                col += (int)vl;
            }
        }

        exp >>= 1U;
    }

    for (int i = 0; i < 8; ++i) {
        int col = 0;
        while (col < 8) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(res[i] + col), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst[i] + col), vrow, vl);
            col += (int)vl;
        }
    }
}
