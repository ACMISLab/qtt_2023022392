/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3121
 * Dataset record id: teacher::codenet_75b2cc16ce77ec7a_variant_b::grounded_direct_v1
 * sample_id: codenet_75b2cc16ce77ec7a_variant_b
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
void matrix_pow_mod_scalar(const int *matrix, int *result, int n, unsigned long long exp, int mod) {
    int i, j, k, idx;
    if (n <= 0) return;

    int total = n * n;
    if (mod <= 0) {
        idx = 0;
        while (idx < total) {
            result[idx] = 0;
            idx++;
        }
        return;
    }

    int base[total];
    int acc[total];
    int tmp[total];

    idx = 0;
    while (idx < total) {
        int v = matrix[idx] % mod;
        if (v < 0) v += mod;
        base[idx] = v;
        acc[idx] = 0;
        idx++;
    }

    i = 0;
    while (i < n) {
        acc[i * n + i] = 1 % mod;
        i++;
    }

    while (exp > 0ULL) {
        if ((exp & 1ULL) != 0ULL) {
            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    long long sum = 0;
                    k = 0;
                    while (k < n) {
                        sum = (sum + (long long)acc[i * n + k] * base[k * n + j]) % mod;
                        k++;
                    }
                    tmp[i * n + j] = (int)sum;
                    j++;
                }
                i++;
            }
            idx = 0;
            while (idx < total) {
                acc[idx] = tmp[idx];
                idx++;
            }
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                long long sum = 0;
                k = 0;
                while (k < n) {
                    sum = (sum + (long long)base[i * n + k] * base[k * n + j]) % mod;
                    k++;
                }
                tmp[i * n + j] = (int)sum;
                j++;
            }
            i++;
        }

        idx = 0;
        while (idx < total) {
            base[idx] = tmp[idx];
            idx++;
        }
        exp >>= 1;
    }

    idx = 0;
    while (idx < total) {
        result[idx] = acc[idx];
        idx++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_pow_mod_scalar(const int *matrix, int *result, int n, unsigned long long exp, int mod)
{
    int i, j, k, idx;
    if (n <= 0) return;

    int total = n * n;
    if (mod <= 0) {
        idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(result + idx, vz, vl);
            idx += (int)vl;
        }
        return;
    }

    int base[total];
    int acc[total];
    int tmp[total];

    idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vsrc = __riscv_vle32_v_i32m1(matrix + idx, vl);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vsrc, mod, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vrem, 0, vl);
        vint32m1_t vnorm = __riscv_vadd_vx_i32m1_m(mneg, vrem, mod, vl);
        __riscv_vse32_v_i32m1(base + idx, vnorm, vl);

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(acc + idx, vz, vl);
        idx += (int)vl;
    }

    i = 0;
    while (i < n) {
        acc[i * n + i] = 1 % mod;
        i++;
    }

    while (exp > 0ULL) {
        if ((exp & 1ULL) != 0ULL) {
            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    const ptrdiff_t col_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int32_t);
                    size_t vlmax64 = __riscv_vsetvlmax_e64m2();
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);
                    k = 0;
                    while (k < n) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));

                        const int32_t *arow = (const int32_t *)(acc + (ptrdiff_t)i * (ptrdiff_t)n + k);
                        vint32m1_t va = __riscv_vle32_v_i32m1(arow, vl);

                        const int32_t *bcol = (const int32_t *)(base + (ptrdiff_t)k * (ptrdiff_t)n + j);
                        vint32m1_t vb = __riscv_vlse32_v_i32m1(bcol, col_stride, vl);

                        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(va, vb, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                        vacc = __riscv_vrem_vx_i64m2(vacc, (long)mod, vl);

                        k += (int)vl;
                    }

                    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax64);
                    long long sum = 0;
                    __riscv_vse64_v_i64m1((int64_t *)&sum, vred, 1);
                    sum %= mod;
                    tmp[i * n + j] = (int)sum;
                    j++;
                }
                i++;
            }

            idx = 0;
            while (idx < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
                vint32m1_t vt = __riscv_vle32_v_i32m1(tmp + idx, vl);
                __riscv_vse32_v_i32m1(acc + idx, vt, vl);
                idx += (int)vl;
            }
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                const ptrdiff_t col_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int32_t);
                size_t vlmax64 = __riscv_vsetvlmax_e64m2();
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);
                k = 0;
                while (k < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));

                    const int32_t *arow = (const int32_t *)(base + (ptrdiff_t)i * (ptrdiff_t)n + k);
                    vint32m1_t va = __riscv_vle32_v_i32m1(arow, vl);

                    const int32_t *bcol = (const int32_t *)(base + (ptrdiff_t)k * (ptrdiff_t)n + j);
                    vint32m1_t vb = __riscv_vlse32_v_i32m1(bcol, col_stride, vl);

                    vint64m2_t vprod = __riscv_vwmul_vv_i64m2(va, vb, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                    vacc = __riscv_vrem_vx_i64m2(vacc, (long)mod, vl);

                    k += (int)vl;
                }

                vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax64);
                long long sum = 0;
                __riscv_vse64_v_i64m1((int64_t *)&sum, vred, 1);
                sum %= mod;
                tmp[i * n + j] = (int)sum;
                j++;
            }
            i++;
        }

        idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vt = __riscv_vle32_v_i32m1(tmp + idx, vl);
            __riscv_vse32_v_i32m1(base + idx, vt, vl);
            idx += (int)vl;
        }

        exp >>= 1;
    }

    idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t va = __riscv_vle32_v_i32m1(acc + idx, vl);
        __riscv_vse32_v_i32m1(result + idx, va, vl);
        idx += (int)vl;
    }
}
