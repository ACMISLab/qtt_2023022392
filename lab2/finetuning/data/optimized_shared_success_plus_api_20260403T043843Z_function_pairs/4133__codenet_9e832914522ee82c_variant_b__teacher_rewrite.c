/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4133
 * Dataset record id: teacher::codenet_9e832914522ee82c_variant_b::grounded_direct_v1
 * sample_id: codenet_9e832914522ee82c_variant_b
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
void matrix_power_mod_blocked(int n, const long long input[n][n], unsigned long long exp, long long mod, long long out[n][n]) {
    int i, j, k, ii, jj, kk;
    const int block = 4;

    if (n <= 0) {
        return;
    }

    if (mod <= 0) {
        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                out[i][j] = 0;
            }
        }
        return;
    }

    long long base[n][n];
    long long result[n][n];
    long long temp[n][n];

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            long long v = input[i][j] % mod;
            if (v < 0) {
                v += mod;
            }
            base[i][j] = v;
            result[i][j] = (i == j) ? (1 % mod) : 0;
        }
    }

    while (exp != 0ULL) {
        if (exp & 1ULL) {
            for (i = 0; i < n; ++i) {
                for (j = 0; j < n; ++j) {
                    temp[i][j] = 0;
                }
            }

            for (ii = 0; ii < n; ii += block) {
                int i_end = ii + block;
                if (i_end > n) i_end = n;
                for (kk = 0; kk < n; kk += block) {
                    int k_end = kk + block;
                    if (k_end > n) k_end = n;
                    for (jj = 0; jj < n; jj += block) {
                        int j_end = jj + block;
                        if (j_end > n) j_end = n;
                        for (i = ii; i < i_end; ++i) {
                            for (k = kk; k < k_end; ++k) {
                                long long left = result[i][k];
                                if (left == 0) continue;
                                for (j = jj; j < j_end; ++j) {
                                    long long add = (long long)(((__int128)left * base[k][j]) % mod);
                                    temp[i][j] = (long long)(((__int128)temp[i][j] + add) % mod);
                                }
                            }
                        }
                    }
                }
            }

            for (i = 0; i < n; ++i) {
                for (j = 0; j < n; ++j) {
                    result[i][j] = temp[i][j];
                }
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                temp[i][j] = 0;
            }
        }

        for (ii = 0; ii < n; ii += block) {
            int i_end = ii + block;
            if (i_end > n) i_end = n;
            for (kk = 0; kk < n; kk += block) {
                int k_end = kk + block;
                if (k_end > n) k_end = n;
                for (jj = 0; jj < n; jj += block) {
                    int j_end = jj + block;
                    if (j_end > n) j_end = n;
                    for (i = ii; i < i_end; ++i) {
                        for (k = kk; k < k_end; ++k) {
                            long long left = base[i][k];
                            if (left == 0) continue;
                            for (j = jj; j < j_end; ++j) {
                                long long add = (long long)(((__int128)left * base[k][j]) % mod);
                                temp[i][j] = (long long)(((__int128)temp[i][j] + add) % mod);
                            }
                        }
                    }
                }
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                base[i][j] = temp[i][j];
            }
        }

        exp >>= 1;
    }

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            out[i][j] = result[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_mod_blocked(int n, const long long input[n][n], unsigned long long exp, long long mod, long long out[n][n])
{
    int i, j, k, ii, jj, kk;
    const int block = 4;

    if (n <= 0) {
        return;
    }

    if (mod <= 0) {
        for (i = 0; i < n; ++i) {
            int col = 0;
            while (col < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)&out[i][col], vz, vl);
                col += (int)vl;
            }
        }
        return;
    }

    long long base[n][n];
    long long result[n][n];
    long long temp[n][n];

    for (i = 0; i < n; ++i) {
        int col = 0;
        while (col < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
            vint64m1_t vin = __riscv_vle64_v_i64m1((const int64_t *)&input[i][col], vl);
            long long buf[vl];
            __riscv_vse64_v_i64m1((int64_t *)buf, vin, vl);
            for (size_t t = 0; t < vl; ++t) {
                long long v = buf[t] % mod;
                if (v < 0) v += mod;
                buf[t] = v;
            }
            vint64m1_t vbase = __riscv_vle64_v_i64m1((const int64_t *)buf, vl);
            __riscv_vse64_v_i64m1((int64_t *)&base[i][col], vbase, vl);
            col += (int)vl;
        }

        int colz = 0;
        while (colz < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - colz));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)&result[i][colz], vz, vl);
            colz += (int)vl;
        }
        result[i][i] = 1 % mod;
    }

    while (exp != 0ULL) {
        if (exp & 1ULL) {
            for (i = 0; i < n; ++i) {
                int col = 0;
                while (col < n) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
                    vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                    __riscv_vse64_v_i64m1((int64_t *)&temp[i][col], vz, vl);
                    col += (int)vl;
                }
            }

            for (ii = 0; ii < n; ii += block) {
                int i_end = ii + block;
                if (i_end > n) i_end = n;
                for (kk = 0; kk < n; kk += block) {
                    int k_end = kk + block;
                    if (k_end > n) k_end = n;
                    for (jj = 0; jj < n; jj += block) {
                        int j_end = jj + block;
                        if (j_end > n) j_end = n;
                        for (i = ii; i < i_end; ++i) {
                            for (k = kk; k < k_end; ++k) {
                                long long left = result[i][k];
                                if (left == 0) continue;

                                int col = jj;
                                while (col < j_end) {
                                    size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - col));
                                    vint64m1_t vtemp = __riscv_vle64_v_i64m1((const int64_t *)&temp[i][col], vl);
                                    vint64m1_t vbase = __riscv_vle64_v_i64m1((const int64_t *)&base[k][col], vl);

                                    long long bbuf[vl];
                                    long long addbuf[vl];
                                    long long sumbuf[vl];

                                    __riscv_vse64_v_i64m1((int64_t *)bbuf, vbase, vl);
                                    for (size_t t = 0; t < vl; ++t) {
                                        addbuf[t] = (long long)(((__int128)left * bbuf[t]) % mod);
                                    }

                                    vint64m1_t vadd = __riscv_vle64_v_i64m1((const int64_t *)addbuf, vl);
                                    vint64m1_t vsum = __riscv_vadd_vv_i64m1(vtemp, vadd, vl);
                                    __riscv_vse64_v_i64m1((int64_t *)sumbuf, vsum, vl);

                                    for (size_t t = 0; t < vl; ++t) {
                                        long long x = sumbuf[t] % mod;
                                        if (x < 0) x += mod;
                                        sumbuf[t] = x;
                                    }

                                    vint64m1_t vnorm = __riscv_vle64_v_i64m1((const int64_t *)sumbuf, vl);
                                    __riscv_vse64_v_i64m1((int64_t *)&temp[i][col], vnorm, vl);
                                    col += (int)vl;
                                }
                            }
                        }
                    }
                }
            }

            for (i = 0; i < n; ++i) {
                int col = 0;
                while (col < n) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
                    vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)&temp[i][col], vl);
                    __riscv_vse64_v_i64m1((int64_t *)&result[i][col], v, vl);
                    col += (int)vl;
                }
            }
        }

        for (i = 0; i < n; ++i) {
            int col = 0;
            while (col < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)&temp[i][col], vz, vl);
                col += (int)vl;
            }
        }

        for (ii = 0; ii < n; ii += block) {
            int i_end = ii + block;
            if (i_end > n) i_end = n;
            for (kk = 0; kk < n; kk += block) {
                int k_end = kk + block;
                if (k_end > n) k_end = n;
                for (jj = 0; jj < n; jj += block) {
                    int j_end = jj + block;
                    if (j_end > n) j_end = n;
                    for (i = ii; i < i_end; ++i) {
                        for (k = kk; k < k_end; ++k) {
                            long long left = base[i][k];
                            if (left == 0) continue;

                            int col = jj;
                            while (col < j_end) {
                                size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - col));
                                vint64m1_t vtemp = __riscv_vle64_v_i64m1((const int64_t *)&temp[i][col], vl);
                                vint64m1_t vbase = __riscv_vle64_v_i64m1((const int64_t *)&base[k][col], vl);

                                long long bbuf[vl];
                                long long addbuf[vl];
                                long long sumbuf[vl];

                                __riscv_vse64_v_i64m1((int64_t *)bbuf, vbase, vl);
                                for (size_t t = 0; t < vl; ++t) {
                                    addbuf[t] = (long long)(((__int128)left * bbuf[t]) % mod);
                                }

                                vint64m1_t vadd = __riscv_vle64_v_i64m1((const int64_t *)addbuf, vl);
                                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vtemp, vadd, vl);
                                __riscv_vse64_v_i64m1((int64_t *)sumbuf, vsum, vl);

                                for (size_t t = 0; t < vl; ++t) {
                                    long long x = sumbuf[t] % mod;
                                    if (x < 0) x += mod;
                                    sumbuf[t] = x;
                                }

                                vint64m1_t vnorm = __riscv_vle64_v_i64m1((const int64_t *)sumbuf, vl);
                                __riscv_vse64_v_i64m1((int64_t *)&temp[i][col], vnorm, vl);
                                col += (int)vl;
                            }
                        }
                    }
                }
            }
        }

        for (i = 0; i < n; ++i) {
            int col = 0;
            while (col < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
                vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)&temp[i][col], vl);
                __riscv_vse64_v_i64m1((int64_t *)&base[i][col], v, vl);
                col += (int)vl;
            }
        }

        exp >>= 1;
    }

    for (i = 0; i < n; ++i) {
        int col = 0;
        while (col < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
            vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)&result[i][col], vl);
            __riscv_vse64_v_i64m1((int64_t *)&out[i][col], v, vl);
            col += (int)vl;
        }
    }
}
