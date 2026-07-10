/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0607
 * Dataset record id: teacher::codenet_18557d70d7f9fd7b_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18557d70d7f9fd7b_variant_b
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
void matrix_power_mod(const int *matrix, int *result, int *workspace, int n, unsigned long long exponent, int mod) {
    int total;
    int i;
    int r;
    int c;
    int k;
    int *temp;
    int *base;

    if (n <= 0) {
        return;
    }

    total = n * n;
    if (mod <= 0) {
        i = 0;
        while (i < total) {
            result[i] = 0;
            i++;
        }
        return;
    }

    temp = workspace;
    base = workspace + total;

    i = 0;
    while (i < total) {
        int v = matrix[i] % mod;
        if (v < 0) {
            v += mod;
        }
        base[i] = v;
        result[i] = 0;
        i++;
    }

    i = 0;
    while (i < n) {
        result[i * n + i] = 1 % mod;
        i++;
    }

    while (exponent > 0ULL) {
        if ((exponent & 1ULL) != 0ULL) {
            r = 0;
            while (r < n) {
                c = 0;
                while (c < n) {
                    long long acc = 0;
                    k = 0;
                    while (k < n) {
                        acc += (long long)result[r * n + k] * base[k * n + c];
                        acc %= mod;
                        k++;
                    }
                    if (acc < 0) {
                        acc += mod;
                    }
                    temp[r * n + c] = (int)acc;
                    c++;
                }
                r++;
            }

            i = 0;
            while (i < total) {
                result[i] = temp[i];
                i++;
            }
        }

        r = 0;
        while (r < n) {
            c = 0;
            while (c < n) {
                long long acc = 0;
                k = 0;
                while (k < n) {
                    acc += (long long)base[r * n + k] * base[k * n + c];
                    acc %= mod;
                    k++;
                }
                if (acc < 0) {
                    acc += mod;
                }
                temp[r * n + c] = (int)acc;
                c++;
            }
            r++;
        }

        i = 0;
        while (i < total) {
            base[i] = temp[i];
            i++;
        }

        exponent >>= 1ULL;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_mod(const int *matrix, int *result, int *workspace, int n, unsigned long long exponent, int mod)
{
    if (n <= 0) {
        return;
    }

    const int total = n * n;
    if (mod <= 0) {
        for (int i = 0; i < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(result + i, vz, vl);
            i += (int)vl;
        }
        return;
    }

    int *temp = workspace;
    int *base = workspace + total;

    for (int i = 0; i < total; ++i) {
        int v = matrix[i] % mod;
        if (v < 0) {
            v += mod;
        }
        base[i] = v;
    }

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(result + i, vz, vl);
        i += (int)vl;
    }

    const int one = 1 % mod;
    for (int i = 0; i < n; ++i) {
        result[i * n + i] = one;
    }

    const long long modll = (long long)mod;

    while (exponent > 0ULL) {
        if ((exponent & 1ULL) != 0ULL) {
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < n; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                    for (int k = 0; k < n; ++k) {
                        const int a = result[r * n + k];
                        vint32m1_t vb = __riscv_vle32_v_i32m1(base + k * n + c, vl);
                        vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vb, a, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                        vacc = __riscv_vrem_vx_i64m2(vacc, modll, vl);
                    }

                    vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(vacc, vl);
                    __riscv_vse32_v_i32m1(temp + r * n + c, vout, vl);
                    c += (int)vl;
                }
            }

            for (int i = 0; i < total; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
                vint32m1_t vt = __riscv_vle32_v_i32m1(temp + i, vl);
                __riscv_vse32_v_i32m1(result + i, vt, vl);
                i += (int)vl;
            }
        }

        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                for (int k = 0; k < n; ++k) {
                    const int a = base[r * n + k];
                    vint32m1_t vb = __riscv_vle32_v_i32m1(base + k * n + c, vl);
                    vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vb, a, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                    vacc = __riscv_vrem_vx_i64m2(vacc, modll, vl);
                }

                vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(vacc, vl);
                __riscv_vse32_v_i32m1(temp + r * n + c, vout, vl);
                c += (int)vl;
            }
        }

        for (int i = 0; i < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vt = __riscv_vle32_v_i32m1(temp + i, vl);
            __riscv_vse32_v_i32m1(base + i, vt, vl);
            i += (int)vl;
        }

        exponent >>= 1ULL;
    }
}
