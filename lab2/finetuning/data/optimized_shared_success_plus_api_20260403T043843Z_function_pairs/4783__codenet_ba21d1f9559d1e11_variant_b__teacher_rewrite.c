/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4783
 * Dataset record id: teacher::codenet_ba21d1f9559d1e11_variant_b::grounded_direct_v1
 * sample_id: codenet_ba21d1f9559d1e11_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int matrix_mod_power(const int *input, int n, unsigned int exponent, int mod, int *output) {
    if (input == 0 || output == 0 || n <= 0 || mod <= 0) {
        return -1;
    }

    int base[n][n];
    int temp[n][n];
    int i = 0;

    while (i < n) {
        int j = 0;
        while (j < n) {
            int idx = i * n + j;
            int v = input[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            base[i][j] = v;
            output[idx] = (i == j) ? (1 % mod) : 0;
            ++j;
        }
        ++i;
    }

    while (exponent > 0) {
        if (exponent & 1u) {
            i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    long long acc = 0;
                    int k = 0;
                    while (k < n) {
                        acc = (acc + (long long)output[i * n + k] * base[k][j]) % mod;
                        ++k;
                    }
                    if (acc < 0) {
                        acc += mod;
                    }
                    temp[i][j] = (int)acc;
                    ++j;
                }
                ++i;
            }

            i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    output[i * n + j] = temp[i][j];
                    ++j;
                }
                ++i;
            }
        }

        exponent >>= 1u;
        if (exponent == 0) {
            break;
        }

        i = 0;
        while (i < n) {
            int j = 0;
            while (j < n) {
                long long acc = 0;
                int k = 0;
                while (k < n) {
                    acc = (acc + (long long)base[i][k] * base[k][j]) % mod;
                    ++k;
                }
                if (acc < 0) {
                    acc += mod;
                }
                temp[i][j] = (int)acc;
                ++j;
            }
            ++i;
        }

        i = 0;
        while (i < n) {
            int j = 0;
            while (j < n) {
                base[i][j] = temp[i][j];
                ++j;
            }
            ++i;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_mod_power(const int *input, int n, unsigned int exponent, int mod, int *output)
{
    if (input == 0 || output == 0 || n <= 0 || mod <= 0) {
        return -1;
    }

    int base[n][n];
    int temp[n][n];
    int *base_flat = &base[0][0];
    int *temp_flat = &temp[0][0];

    const int one_mod = 1 % mod;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int idx = i * n + j;
            int v = input[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            base_flat[idx] = v;
            output[idx] = (i == j) ? one_mod : 0;
        }
    }

    const int64_t mod64 = (int64_t)mod;

    while (exponent > 0) {
        if (exponent & 1u) {
            for (int i = 0; i < n; ++i) {
                int *c_row = temp_flat + i * n;
                const int *a_row = output + i * n;

                for (int j = 0; j < n; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                    for (int k = 0; k < n; ++k) {
                        int a_scalar = a_row[k];
                        if (a_scalar == 0) {
                            continue;
                        }

                        const int *b_row = base_flat + k * n;
                        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j), vl);
                        vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vb, a_scalar, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                        vacc = __riscv_vrem_vx_i64m2(vacc, mod64, vl);
                    }

                    vint32m1_t vout = __riscv_vnclip_wx_i32m1(vacc, 0, 0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(c_row + j), vout, vl);
                    j += (int)vl;
                }
            }

            int total = n * n;
            int p = 0;
            while (p < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temp_flat + p), vl);
                __riscv_vse32_v_i32m1((int32_t *)(output + p), v, vl);
                p += (int)vl;
            }
        }

        exponent >>= 1u;
        if (exponent == 0) {
            break;
        }

        for (int i = 0; i < n; ++i) {
            int *c_row = temp_flat + i * n;
            const int *a_row = base_flat + i * n;

            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                for (int k = 0; k < n; ++k) {
                    int a_scalar = a_row[k];
                    if (a_scalar == 0) {
                        continue;
                    }

                    const int *b_row = base_flat + k * n;
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j), vl);
                    vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vb, a_scalar, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                    vacc = __riscv_vrem_vx_i64m2(vacc, mod64, vl);
                }

                vint32m1_t vout = __riscv_vnclip_wx_i32m1(vacc, 0, 0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(c_row + j), vout, vl);
                j += (int)vl;
            }
        }

        int total = n * n;
        int p = 0;
        while (p < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temp_flat + p), vl);
            __riscv_vse32_v_i32m1((int32_t *)(base_flat + p), v, vl);
            p += (int)vl;
        }
    }

    return 0;
}
