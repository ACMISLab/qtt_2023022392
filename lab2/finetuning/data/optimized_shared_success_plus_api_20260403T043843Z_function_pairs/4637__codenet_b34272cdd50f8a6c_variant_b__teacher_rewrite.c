/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4637
 * Dataset record id: teacher::codenet_b34272cdd50f8a6c_variant_b::grounded_direct_v1
 * sample_id: codenet_b34272cdd50f8a6c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void matrix_power_apply_mod(const int *matrix,
                            const int *input,
                            int *output,
                            int n,
                            unsigned long long exponent,
                            int mod,
                            int *mat_buf_a,
                            int *mat_buf_b,
                            int *vec_buf) {
    int i, j, k;
    int *cur = mat_buf_a;
    int *next = mat_buf_b;

    if (n <= 0) {
        return;
    }

    if (mod <= 0) {
        for (i = 0; i < n; ++i) {
            output[i] = 0;
        }
        return;
    }

    for (i = 0; i < n; ++i) {
        int x = input[i] % mod;
        if (x < 0) x += mod;
        output[i] = x;
        for (j = 0; j < n; ++j) {
            int v = matrix[i * n + j] % mod;
            if (v < 0) v += mod;
            cur[i * n + j] = v;
        }
    }

    while (exponent != 0ULL) {
        if ((exponent & 1ULL) != 0ULL) {
            for (i = 0; i < n; ++i) {
                long long acc = 0;
                for (j = 0; j < n; ++j) {
                    acc += (long long)cur[i * n + j] * output[j];
                    if (acc >= 4611686018427387904LL) {
                        acc %= mod;
                    }
                }
                vec_buf[i] = (int)(acc % mod);
            }
            for (i = 0; i < n; ++i) {
                output[i] = vec_buf[i];
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                long long acc = 0;
                for (k = 0; k < n; ++k) {
                    acc += (long long)cur[i * n + k] * cur[k * n + j];
                    if (acc >= 4611686018427387904LL) {
                        acc %= mod;
                    }
                }
                next[i * n + j] = (int)(acc % mod);
            }
        }

        {
            int *tmp = cur;
            cur = next;
            next = tmp;
        }

        exponent >>= 1ULL;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_apply_mod(const int *matrix, const int *input, int *output, int n, unsigned long long exponent, int mod, int *mat_buf_a, int *mat_buf_b, int *vec_buf)
{
    int i, j, k;
    int *cur = mat_buf_a;
    int *next = mat_buf_b;

    if (n <= 0) {
        return;
    }

    if (mod <= 0) {
        for (i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(output + i, vz, vl);
            i += (int)vl;
        }
        return;
    }

    for (i = 0; i < n; ++i) {
        int x = input[i] % mod;
        if (x < 0) x += mod;
        output[i] = x;
        for (j = 0; j < n; ++j) {
            int v = matrix[i * n + j] % mod;
            if (v < 0) v += mod;
            cur[i * n + j] = v;
        }
    }

    while (exponent != 0ULL) {
        if ((exponent & 1ULL) != 0ULL) {
            for (i = 0; i < n; ++i) {
                long long acc = 0;
                const int *row = cur + i * n;
                for (j = 0; j < n; ++j) {
                    acc += (long long)row[j] * output[j];
                    if (acc >= 4611686018427387904LL) {
                        acc %= mod;
                    }
                }
                vec_buf[i] = (int)(acc % mod);
            }

            for (i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(vec_buf + i, vl);
                __riscv_vse32_v_i32m1(output + i, vsrc, vl);
                i += (int)vl;
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                long long acc = 0;
                for (k = 0; k < n; ++k) {
                    acc += (long long)cur[i * n + k] * cur[k * n + j];
                    if (acc >= 4611686018427387904LL) {
                        acc %= mod;
                    }
                }
                next[i * n + j] = (int)(acc % mod);
            }
        }

        {
            int *tmp = cur;
            cur = next;
            next = tmp;
        }

        exponent >>= 1ULL;
    }
}
