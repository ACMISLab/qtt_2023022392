/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2817
 * Dataset record id: teacher::codenet_6797c4cf347107a4_variant_b::grounded_direct_v1
 * sample_id: codenet_6797c4cf347107a4_variant_b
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
void matrix_power_mod(int n, unsigned int exponent, long long mod, const long long base[n][n], long long out[n][n]) {
    int i, j, k;
    if (n <= 0 || mod <= 0) {
        return;
    }

    long long result[n][n];
    long long power[n][n];
    long long temp[n][n];

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            long long v = base[i][j] % mod;
            if (v < 0) {
                v += mod;
            }
            power[i][j] = v;
            result[i][j] = (i == j) ? (1 % mod) : 0;
        }
    }

    while (exponent > 0u) {
        if ((exponent & 1u) != 0u) {
            for (i = 0; i < n; ++i) {
                for (j = 0; j < n; ++j) {
                    long long sum = 0;
                    for (k = 0; k < n; ++k) {
                        sum = (sum + (result[i][k] * power[k][j]) % mod) % mod;
                    }
                    temp[i][j] = sum;
                }
            }
            for (i = 0; i < n; ++i) {
                for (j = 0; j < n; ++j) {
                    result[i][j] = temp[i][j];
                }
            }
        }

        exponent >>= 1u;

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                long long sum = 0;
                for (k = 0; k < n; ++k) {
                    sum = (sum + (power[i][k] * power[k][j]) % mod) % mod;
                }
                temp[i][j] = sum;
            }
        }
        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                power[i][j] = temp[i][j];
            }
        }
    }

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            out[i][j] = result[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_mod(int n, unsigned int exponent, long long mod, const long long base[n][n], long long out[n][n]) {
    if (n <= 0 || mod <= 0) {
        return;
    }

    long long result[n][n];
    long long power[n][n];
    long long temp[n][n];

    const long long one_mod = 1 % mod;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));

            vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(const void *)&base[i][j], vl);
            v = __riscv_vrem_vx_i64m1(v, mod, vl);
            vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(v, 0, vl);
            v = __riscv_vadd_vx_i64m1_m(mneg, v, mod, vl);
            __riscv_vse64_v_i64m1((int64_t *)(void *)&power[i][j], v, vl);

            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(void *)&result[i][j], vz, vl);

            j += (int)vl;
        }
        result[i][i] = one_mod;
    }

    while (exponent > 0u) {
        if ((exponent & 1u) != 0u) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

                    for (int k = 0; k < n; ++k) {
                        long long a = result[i][k];
                        if (a == 0) {
                            continue;
                        }

                        vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)(const void *)&power[k][j], vl);
                        vint64m1_t vprod = __riscv_vmul_vx_i64m1(vb, a, vl);
                        vprod = __riscv_vrem_vx_i64m1(vprod, mod, vl);
                        vsum = __riscv_vadd_vv_i64m1(vsum, vprod, vl);
                        vsum = __riscv_vrem_vx_i64m1(vsum, mod, vl);
                    }

                    __riscv_vse64_v_i64m1((int64_t *)(void *)&temp[i][j], vsum, vl);
                    j += (int)vl;
                }
            }

            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                    vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(const void *)&temp[i][j], vl);
                    __riscv_vse64_v_i64m1((int64_t *)(void *)&result[i][j], v, vl);
                    j += (int)vl;
                }
            }
        }

        exponent >>= 1u;

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

                for (int k = 0; k < n; ++k) {
                    long long a = power[i][k];
                    if (a == 0) {
                        continue;
                    }

                    vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)(const void *)&power[k][j], vl);
                    vint64m1_t vprod = __riscv_vmul_vx_i64m1(vb, a, vl);
                    vprod = __riscv_vrem_vx_i64m1(vprod, mod, vl);
                    vsum = __riscv_vadd_vv_i64m1(vsum, vprod, vl);
                    vsum = __riscv_vrem_vx_i64m1(vsum, mod, vl);
                }

                __riscv_vse64_v_i64m1((int64_t *)(void *)&temp[i][j], vsum, vl);
                j += (int)vl;
            }
        }

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(const void *)&temp[i][j], vl);
                __riscv_vse64_v_i64m1((int64_t *)(void *)&power[i][j], v, vl);
                j += (int)vl;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(const void *)&result[i][j], vl);
            __riscv_vse64_v_i64m1((int64_t *)(void *)&out[i][j], v, vl);
            j += (int)vl;
        }
    }
}
