/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3041
 * Dataset record id: teacher::codenet_711fe7e4365de87a_variant_b::grounded_direct_v1
 * sample_id: codenet_711fe7e4365de87a_variant_b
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
void matrix_power_mod_blocked(int n, const int base[n][n], unsigned int exponent, int mod, int out[n][n]) {
    int acc[n][n];
    int cur[n][n];
    int tmp[n][n];
    const int tile = 4;
    int id, i, j, k, bi, bj, bk;

    if (n <= 0) {
        return;
    }

    id = (mod > 0) ? (1 % mod) : 1;

    i = 0;
    while (i < n) {
        j = 0;
        while (j < n) {
            int v = base[i][j];
            acc[i][j] = (i == j) ? id : 0;
            if (mod > 0) {
                v %= mod;
                if (v < 0) {
                    v += mod;
                }
            }
            cur[i][j] = v;
            j++;
        }
        i++;
    }

    while (exponent > 0u) {
        if ((exponent & 1u) != 0u) {
            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    tmp[i][j] = 0;
                    j++;
                }
                i++;
            }

            bi = 0;
            while (bi < n) {
                bk = 0;
                while (bk < n) {
                    bj = 0;
                    while (bj < n) {
                        i = bi;
                        while (i < bi + tile && i < n) {
                            k = bk;
                            while (k < bk + tile && k < n) {
                                int a = acc[i][k];
                                j = bj;
                                while (j < bj + tile && j < n) {
                                    long long v = (long long)tmp[i][j] + (long long)a * (long long)cur[k][j];
                                    if (mod > 0) {
                                        v %= mod;
                                        if (v < 0) {
                                            v += mod;
                                        }
                                    }
                                    tmp[i][j] = (int)v;
                                    j++;
                                }
                                k++;
                            }
                            i++;
                        }
                        bj += tile;
                    }
                    bk += tile;
                }
                bi += tile;
            }

            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    acc[i][j] = tmp[i][j];
                    j++;
                }
                i++;
            }
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                tmp[i][j] = 0;
                j++;
            }
            i++;
        }

        bi = 0;
        while (bi < n) {
            bk = 0;
            while (bk < n) {
                bj = 0;
                while (bj < n) {
                    i = bi;
                    while (i < bi + tile && i < n) {
                        k = bk;
                        while (k < bk + tile && k < n) {
                            int a = cur[i][k];
                            j = bj;
                            while (j < bj + tile && j < n) {
                                long long v = (long long)tmp[i][j] + (long long)a * (long long)cur[k][j];
                                if (mod > 0) {
                                    v %= mod;
                                    if (v < 0) {
                                        v += mod;
                                    }
                                }
                                tmp[i][j] = (int)v;
                                j++;
                            }
                            k++;
                        }
                        i++;
                    }
                    bj += tile;
                }
                bk += tile;
            }
            bi += tile;
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                cur[i][j] = tmp[i][j];
                j++;
            }
            i++;
        }

        exponent >>= 1u;
    }

    i = 0;
    while (i < n) {
        j = 0;
        while (j < n) {
            out[i][j] = acc[i][j];
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_mod_blocked(int n, const int base[n][n], unsigned int exponent, int mod, int out[n][n])
{
    int acc[n][n];
    int cur[n][n];
    int tmp[n][n];
    const int tile = 4;

    if (n <= 0) {
        return;
    }

    const long long modll = (long long)mod;
    const int id = (mod > 0) ? (1 % mod) : 1;

    for (int i = 0; i < n; ++i) {
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)&base[i][j], vl);
            if (mod > 0) {
                vbase = __riscv_vrem_vx_i32m1(vbase, mod, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vbase, 0, vl);
                vbase = __riscv_vadd_vx_i32m1_m(mneg, vbase, mod, vl);
            }
            __riscv_vse32_v_i32m1((int32_t *)&cur[i][j], vbase, vl);

            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (unsigned)j, vl);
            vbool32_t meq = __riscv_vmseq_vx_u32m1_b32(vcol, (unsigned)i, vl);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vacc = __riscv_vadd_vx_i32m1_m(meq, vacc, id, vl);
            __riscv_vse32_v_i32m1((int32_t *)&acc[i][j], vacc, vl);

            j += (int)vl;
        }
    }

    while (exponent > 0u) {
        if ((exponent & 1u) != 0u) {
            for (int i = 0; i < n; ++i) {
                int j = 0;
                while (j < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&tmp[i][j], vz, vl);
                    j += (int)vl;
                }
            }

            for (int bi = 0; bi < n; bi += tile) {
                for (int bk = 0; bk < n; bk += tile) {
                    int k_end = bk + tile;
                    if (k_end > n) {
                        k_end = n;
                    }
                    for (int bj = 0; bj < n; bj += tile) {
                        int j_end0 = bj + tile;
                        if (j_end0 > n) {
                            j_end0 = n;
                        }

                        for (int i = bi; i < bi + tile && i < n; ++i) {
                            int j = bj;
                            while (j < j_end0) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end0 - j));

                                if (mod > 0) {
                                    vint32m1_t vtmp32 = __riscv_vle32_v_i32m1((const int32_t *)&tmp[i][j], vl);
                                    vint64m2_t vtmp64 = __riscv_vwadd_vx_i64m2(vtmp32, 0, vl);

                                    for (int k = bk; k < k_end; ++k) {
                                        int a = acc[i][k];
                                        vint32m1_t vcur32 = __riscv_vle32_v_i32m1((const int32_t *)&cur[k][j], vl);
                                        vint64m2_t vcur64 = __riscv_vwadd_vx_i64m2(vcur32, 0, vl);
                                        vint64m2_t vprod = __riscv_vmul_vx_i64m2(vcur64, (long long)a, vl);
                                        vtmp64 = __riscv_vadd_vv_i64m2(vtmp64, vprod, vl);
                                        vtmp64 = __riscv_vrem_vx_i64m2(vtmp64, modll, vl);
                                    }

                                    vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vtmp64, 0, vl);
                                    vtmp64 = __riscv_vadd_vx_i64m2_m(mneg, vtmp64, modll, vl);
                                    vint32m1_t vout32 = __riscv_vnsra_wx_i32m1(vtmp64, 0, vl);
                                    __riscv_vse32_v_i32m1((int32_t *)&tmp[i][j], vout32, vl);
                                } else {
                                    vint32m1_t vtmp32 = __riscv_vle32_v_i32m1((const int32_t *)&tmp[i][j], vl);
                                    for (int k = bk; k < k_end; ++k) {
                                        int a = acc[i][k];
                                        vint32m1_t vcur32 = __riscv_vle32_v_i32m1((const int32_t *)&cur[k][j], vl);
                                        vint32m1_t vprod32 = __riscv_vmul_vx_i32m1(vcur32, a, vl);
                                        vtmp32 = __riscv_vadd_vv_i32m1(vtmp32, vprod32, vl);
                                    }
                                    __riscv_vse32_v_i32m1((int32_t *)&tmp[i][j], vtmp32, vl);
                                }

                                j += (int)vl;
                            }
                        }
                    }
                }
            }

            for (int i = 0; i < n; ++i) {
                int j = 0;
                while (j < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint32m1_t vtmp = __riscv_vle32_v_i32m1((const int32_t *)&tmp[i][j], vl);
                    __riscv_vse32_v_i32m1((int32_t *)&acc[i][j], vtmp, vl);
                    j += (int)vl;
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            int j = 0;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)&tmp[i][j], vz, vl);
                j += (int)vl;
            }
        }

        for (int bi = 0; bi < n; bi += tile) {
            for (int bk = 0; bk < n; bk += tile) {
                int k_end = bk + tile;
                if (k_end > n) {
                    k_end = n;
                }
                for (int bj = 0; bj < n; bj += tile) {
                    int j_end0 = bj + tile;
                    if (j_end0 > n) {
                        j_end0 = n;
                    }

                    for (int i = bi; i < bi + tile && i < n; ++i) {
                        int j = bj;
                        while (j < j_end0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end0 - j));

                            if (mod > 0) {
                                vint32m1_t vtmp32 = __riscv_vle32_v_i32m1((const int32_t *)&tmp[i][j], vl);
                                vint64m2_t vtmp64 = __riscv_vwadd_vx_i64m2(vtmp32, 0, vl);

                                for (int k = bk; k < k_end; ++k) {
                                    int a = cur[i][k];
                                    vint32m1_t vcur32 = __riscv_vle32_v_i32m1((const int32_t *)&cur[k][j], vl);
                                    vint64m2_t vcur64 = __riscv_vwadd_vx_i64m2(vcur32, 0, vl);
                                    vint64m2_t vprod = __riscv_vmul_vx_i64m2(vcur64, (long long)a, vl);
                                    vtmp64 = __riscv_vadd_vv_i64m2(vtmp64, vprod, vl);
                                    vtmp64 = __riscv_vrem_vx_i64m2(vtmp64, modll, vl);
                                }

                                vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vtmp64, 0, vl);
                                vtmp64 = __riscv_vadd_vx_i64m2_m(mneg, vtmp64, modll, vl);
                                vint32m1_t vout32 = __riscv_vnsra_wx_i32m1(vtmp64, 0, vl);
                                __riscv_vse32_v_i32m1((int32_t *)&tmp[i][j], vout32, vl);
                            } else {
                                vint32m1_t vtmp32 = __riscv_vle32_v_i32m1((const int32_t *)&tmp[i][j], vl);
                                for (int k = bk; k < k_end; ++k) {
                                    int a = cur[i][k];
                                    vint32m1_t vcur32 = __riscv_vle32_v_i32m1((const int32_t *)&cur[k][j], vl);
                                    vint32m1_t vprod32 = __riscv_vmul_vx_i32m1(vcur32, a, vl);
                                    vtmp32 = __riscv_vadd_vv_i32m1(vtmp32, vprod32, vl);
                                }
                                __riscv_vse32_v_i32m1((int32_t *)&tmp[i][j], vtmp32, vl);
                            }

                            j += (int)vl;
                        }
                    }
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            int j = 0;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint32m1_t vtmp = __riscv_vle32_v_i32m1((const int32_t *)&tmp[i][j], vl);
                __riscv_vse32_v_i32m1((int32_t *)&cur[i][j], vtmp, vl);
                j += (int)vl;
            }
        }

        exponent >>= 1u;
    }

    for (int i = 0; i < n; ++i) {
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)&acc[i][j], vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[i][j], vacc, vl);
            j += (int)vl;
        }
    }
}
