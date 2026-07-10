/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0356
 * Dataset record id: teacher::codenet_04d3b2e585bbb29d_variant_b::grounded_direct_v1
 * sample_id: codenet_04d3b2e585bbb29d_variant_b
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
int apply_matrix_pow_mod(const int *src_matrix, const int *src_vector, int *dst_vector, int n, unsigned int exponent, int mod)
{
    if (!src_matrix || !src_vector || !dst_vector || n <= 0 || n > 32 || mod <= 1) {
        return -1;
    }

    int base[32 * 32];
    int acc[32 * 32];
    int tmp[32 * 32];

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int m = src_matrix[i * n + j] % mod;
            if (m < 0) {
                m += mod;
            }
            base[i * n + j] = m;
            acc[i * n + j] = (i == j) ? (1 % mod) : 0;
        }
    }

    while (exponent > 0U) {
        if (exponent & 1U) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    long long sum = 0;
                    for (int k = 0; k < n; ++k) {
                        sum = (sum + (long long)acc[i * n + k] * base[k * n + j]) % mod;
                    }
                    tmp[i * n + j] = (int)sum;
                }
            }
            for (int i = 0; i < n * n; ++i) {
                acc[i] = tmp[i];
            }
        }

        exponent >>= 1U;
        if (exponent == 0U) {
            break;
        }

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                long long sum = 0;
                for (int k = 0; k < n; ++k) {
                    sum = (sum + (long long)base[i * n + k] * base[k * n + j]) % mod;
                }
                tmp[i * n + j] = (int)sum;
            }
        }
        for (int i = 0; i < n * n; ++i) {
            base[i] = tmp[i];
        }
    }

    int checksum = 0;
    for (int i = 0; i < n; ++i) {
        long long sum = 0;
        for (int j = 0; j < n; ++j) {
            int v = src_vector[j] % mod;
            if (v < 0) {
                v += mod;
            }
            sum = (sum + (long long)acc[i * n + j] * v) % mod;
        }
        dst_vector[i] = (int)sum;
        checksum += dst_vector[i];
        checksum %= mod;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_matrix_pow_mod(const int *src_matrix, const int *src_vector, int *dst_vector, int n, unsigned int exponent, int mod)
{
    if (!src_matrix || !src_vector || !dst_vector || n <= 0 || n > 32 || mod <= 1) {
        return -1;
    }

    int base[32 * 32];
    int acc[32 * 32];
    int tmp[32 * 32];
    int vec_norm[32];
    const int n2 = n * n;
    const long long mod_ll = (long long)mod;
    const int one_mod = 1 % mod;

    for (int i = 0; i < n; ++i) {
        const int row_off = i * n;
        for (int j = 0; j < n; ++j) {
            int m = src_matrix[row_off + j] % mod;
            if (m < 0) {
                m += mod;
            }
            base[row_off + j] = m;
        }

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(acc + row_off + j, vzero, vl);
            j += (int)vl;
        }
        acc[row_off + i] = one_mod;
    }

    for (int j = 0; j < n; ++j) {
        int v = src_vector[j] % mod;
        if (v < 0) {
            v += mod;
        }
        vec_norm[j] = v;
    }

    while (exponent > 0U) {
        if (exponent & 1U) {
            for (int i = 0; i < n; ++i) {
                const int ioff = i * n;
                for (int j = 0; j < n; ++j) {
                    long long sum = 0;
                    int k = 0;
                    const ptrdiff_t col_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);
                    while (k < n) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
                        vint32m1_t va = __riscv_vle32_v_i32m1(acc + ioff + k, vl);
                        const int *colp = base + (ptrdiff_t)k * (ptrdiff_t)n + j;
                        vint32m1_t vb = __riscv_vlse32_v_i32m1(colp, col_stride, vl);
                        vint64m2_t prod = __riscv_vwmul_vv_i64m2(va, vb, vl);
                        vint64m2_t prod_mod = __riscv_vrem_vx_i64m2(prod, mod_ll, vl);
                        vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
                        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(prod_mod, acc0, vl);
                        int64_t partial[1];
                        __riscv_vse64_v_i64m1(partial, red, 1);
                        sum += (long long)partial[0];
                        sum %= mod_ll;
                        k += (int)vl;
                    }
                    tmp[ioff + j] = (int)sum;
                }
            }

            for (int idx = 0; idx < n2; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n2 - idx));
                vint32m1_t vtmp = __riscv_vle32_v_i32m1(tmp + idx, vl);
                __riscv_vse32_v_i32m1(acc + idx, vtmp, vl);
                idx += (int)vl;
            }
        }

        exponent >>= 1U;
        if (exponent == 0U) {
            break;
        }

        for (int i = 0; i < n; ++i) {
            const int ioff = i * n;
            for (int j = 0; j < n; ++j) {
                long long sum = 0;
                int k = 0;
                const ptrdiff_t col_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);
                while (k < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
                    vint32m1_t va = __riscv_vle32_v_i32m1(base + ioff + k, vl);
                    const int *colp = base + (ptrdiff_t)k * (ptrdiff_t)n + j;
                    vint32m1_t vb = __riscv_vlse32_v_i32m1(colp, col_stride, vl);
                    vint64m2_t prod = __riscv_vwmul_vv_i64m2(va, vb, vl);
                    vint64m2_t prod_mod = __riscv_vrem_vx_i64m2(prod, mod_ll, vl);
                    vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
                    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(prod_mod, acc0, vl);
                    int64_t partial[1];
                    __riscv_vse64_v_i64m1(partial, red, 1);
                    sum += (long long)partial[0];
                    sum %= mod_ll;
                    k += (int)vl;
                }
                tmp[ioff + j] = (int)sum;
            }
        }

        for (int idx = 0; idx < n2; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n2 - idx));
            vint32m1_t vtmp = __riscv_vle32_v_i32m1(tmp + idx, vl);
            __riscv_vse32_v_i32m1(base + idx, vtmp, vl);
            idx += (int)vl;
        }
    }

    int checksum = 0;
    for (int i = 0; i < n; ++i) {
        const int ioff = i * n;
        long long sum = 0;
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t va = __riscv_vle32_v_i32m1(acc + ioff + j, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(vec_norm + j, vl);
            vint64m2_t prod = __riscv_vwmul_vv_i64m2(va, vb, vl);
            vint64m2_t prod_mod = __riscv_vrem_vx_i64m2(prod, mod_ll, vl);
            vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(prod_mod, acc0, vl);
            int64_t partial[1];
            __riscv_vse64_v_i64m1(partial, red, 1);
            sum += (long long)partial[0];
            sum %= mod_ll;
            j += (int)vl;
        }
        dst_vector[i] = (int)sum;
        checksum += dst_vector[i];
        checksum %= mod;
    }

    return checksum;
}
