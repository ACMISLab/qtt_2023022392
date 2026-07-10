/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4314
 * Dataset record id: teacher::codenet_a5444f6e05de94cc_variant_b::grounded_direct_v1
 * sample_id: codenet_a5444f6e05de94cc_variant_b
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
void mat4_power_mod(const long long base[4][4], unsigned int exp, long long mod, long long out[4][4]) {
    long long acc[4][4];
    long long cur[4][4];
    long long tmp[4][4];
    int i, j, k;

    if (mod <= 0) {
        i = 0;
        while (i < 4) {
            j = 0;
            while (j < 4) {
                out[i][j] = (i == j) ? 1LL : 0LL;
                j++;
            }
            i++;
        }
        return;
    }

    i = 0;
    while (i < 4) {
        j = 0;
        while (j < 4) {
            long long v = base[i][j] % mod;
            if (v < 0) v += mod;
            cur[i][j] = v;
            acc[i][j] = (i == j) ? (1LL % mod) : 0LL;
            j++;
        }
        i++;
    }

    while (exp) {
        if (exp & 1u) {
            i = 0;
            while (i < 4) {
                j = 0;
                while (j < 4) {
                    long long sum = 0;
                    k = 0;
                    while (k < 4) {
                        sum = (sum + (acc[i][k] * cur[k][j]) % mod) % mod;
                        k++;
                    }
                    tmp[i][j] = sum;
                    j++;
                }
                i++;
            }

            i = 0;
            while (i < 4) {
                j = 0;
                while (j < 4) {
                    acc[i][j] = tmp[i][j];
                    j++;
                }
                i++;
            }
        }

        i = 0;
        while (i < 4) {
            j = 0;
            while (j < 4) {
                long long sum = 0;
                k = 0;
                while (k < 4) {
                    sum = (sum + (cur[i][k] * cur[k][j]) % mod) % mod;
                    k++;
                }
                tmp[i][j] = sum;
                j++;
            }
            i++;
        }

        i = 0;
        while (i < 4) {
            j = 0;
            while (j < 4) {
                cur[i][j] = tmp[i][j];
                j++;
            }
            i++;
        }

        exp >>= 1;
    }

    i = 0;
    while (i < 4) {
        j = 0;
        while (j < 4) {
            out[i][j] = acc[i][j];
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mat4_power_mod(const long long base[4][4], unsigned int exp, long long mod, long long out[4][4])
{
    long long acc[4][4];
    long long cur[4][4];
    long long tmp[4][4];

    if (mod <= 0) {
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                out[i][j] = (i == j) ? 1LL : 0LL;
            }
        }
        return;
    }

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            long long v = base[i][j] % mod;
            if (v < 0) {
                v += mod;
            }
            cur[i][j] = v;
            acc[i][j] = (i == j) ? (1LL % mod) : 0LL;
        }
    }

    const ptrdiff_t col_stride = (ptrdiff_t)4 * (ptrdiff_t)sizeof(long long);
    const size_t vlmax = __riscv_vsetvl_e64m1(4);

    while (exp) {
        if (exp & 1u) {
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    size_t off = 0;
                    size_t n = 4;
                    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);
                    while (n > 0) {
                        const size_t vl = __riscv_vsetvl_e64m1(n);
                        const vint64m1_t a = __riscv_vle64_v_i64m1((const int64_t *)&acc[i][off], vl);
                        const vint64m1_t b = __riscv_vlse64_v_i64m1((const int64_t *)&cur[off][j], col_stride, vl);
                        vint64m1_t prod = __riscv_vmul_vv_i64m1(a, b, vl);
                        prod = __riscv_vrem_vx_i64m1(prod, mod, vl);
                        vsum = __riscv_vadd_vv_i64m1(vsum, prod, vl);
                        vsum = __riscv_vrem_vx_i64m1(vsum, mod, vl);
                        off += vl;
                        n -= vl;
                    }
                    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
                    const vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
                    long long sum = __riscv_vmv_x_s_i64m1_i64(red) % mod;
                    tmp[i][j] = sum;
                }
            }

            for (int i = 0; i < 4; ++i) {
                size_t off = 0;
                size_t n = 4;
                while (n > 0) {
                    const size_t vl = __riscv_vsetvl_e64m1(n);
                    const vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)&tmp[i][off], vl);
                    __riscv_vse64_v_i64m1((int64_t *)&acc[i][off], v, vl);
                    off += vl;
                    n -= vl;
                }
            }
        }

        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                size_t off = 0;
                size_t n = 4;
                vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);
                while (n > 0) {
                    const size_t vl = __riscv_vsetvl_e64m1(n);
                    const vint64m1_t a = __riscv_vle64_v_i64m1((const int64_t *)&cur[i][off], vl);
                    const vint64m1_t b = __riscv_vlse64_v_i64m1((const int64_t *)&cur[off][j], col_stride, vl);
                    vint64m1_t prod = __riscv_vmul_vv_i64m1(a, b, vl);
                    prod = __riscv_vrem_vx_i64m1(prod, mod, vl);
                    vsum = __riscv_vadd_vv_i64m1(vsum, prod, vl);
                    vsum = __riscv_vrem_vx_i64m1(vsum, mod, vl);
                    off += vl;
                    n -= vl;
                }
                const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
                const vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
                long long sum = __riscv_vmv_x_s_i64m1_i64(red) % mod;
                tmp[i][j] = sum;
            }
        }

        for (int i = 0; i < 4; ++i) {
            size_t off = 0;
            size_t n = 4;
            while (n > 0) {
                const size_t vl = __riscv_vsetvl_e64m1(n);
                const vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)&tmp[i][off], vl);
                __riscv_vse64_v_i64m1((int64_t *)&cur[i][off], v, vl);
                off += vl;
                n -= vl;
            }
        }

        exp >>= 1;
    }

    for (int i = 0; i < 4; ++i) {
        size_t off = 0;
        size_t n = 4;
        while (n > 0) {
            const size_t vl = __riscv_vsetvl_e64m1(n);
            const vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)&acc[i][off], vl);
            __riscv_vse64_v_i64m1((int64_t *)&out[i][off], v, vl);
            off += vl;
            n -= vl;
        }
    }
}
