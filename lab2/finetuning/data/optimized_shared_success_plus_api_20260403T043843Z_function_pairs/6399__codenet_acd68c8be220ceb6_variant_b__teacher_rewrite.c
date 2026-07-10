/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6399
 * Dataset record id: teacher::codenet_acd68c8be220ceb6_variant_b::skeleton_first_v1
 * sample_id: codenet_acd68c8be220ceb6_variant_b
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
void matrix3_modexp(const long long seed[3][3], unsigned long long power, long long mod, long long out[3][3]) {
    long long base[3][3];
    long long acc[3][3];
    long long tmp[3][3];
    int i, j, k;

    if (mod < 0) {
        mod = -mod;
    }
    if (mod == 0) {
        for (i = 0; i < 3; ++i) {
            for (j = 0; j < 3; ++j) {
                out[i][j] = 0;
            }
        }
        return;
    }

    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            long long v = seed[i][j] % mod;
            if (v < 0) {
                v += mod;
            }
            base[i][j] = v;
            acc[i][j] = (i == j) ? (1 % mod) : 0;
        }
    }

    while (power > 0) {
        if (power & 1ULL) {
            for (i = 0; i < 3; ++i) {
                for (j = 0; j < 3; ++j) {
                    long long sum = 0;
                    for (k = 0; k < 3; ++k) {
                        sum += (acc[i][k] * base[k][j]) % mod;
                        if (sum >= mod || sum <= -mod) {
                            sum %= mod;
                        }
                    }
                    sum %= mod;
                    if (sum < 0) {
                        sum += mod;
                    }
                    tmp[i][j] = sum;
                }
            }
            for (i = 0; i < 3; ++i) {
                for (j = 0; j < 3; ++j) {
                    acc[i][j] = tmp[i][j];
                }
            }
        }

        for (i = 0; i < 3; ++i) {
            for (j = 0; j < 3; ++j) {
                long long sum = 0;
                for (k = 0; k < 3; ++k) {
                    sum += (base[i][k] * base[k][j]) % mod;
                    if (sum >= mod || sum <= -mod) {
                        sum %= mod;
                    }
                }
                sum %= mod;
                if (sum < 0) {
                    sum += mod;
                }
                tmp[i][j] = sum;
            }
        }
        for (i = 0; i < 3; ++i) {
            for (j = 0; j < 3; ++j) {
                base[i][j] = tmp[i][j];
            }
        }

        power >>= 1;
    }

    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            out[i][j] = acc[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix3_modexp(const long long seed[3][3], unsigned long long power, long long mod, long long out[3][3]) {
    long long base[3][3];
    long long acc[3][3];
    long long tmp[3][3];
    int i, j, k;

    if (mod < 0) {
        mod = -mod;
    }
    if (mod == 0) {
        for (i = 0; i < 3; ++i) {
            unsigned long rem = 3, off = 0;
            while (rem > 0) {
                unsigned long vl = __riscv_vsetvl_e64m1(rem);
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)&out[i][off], vz, vl);
                off += vl;
                rem -= vl;
            }
        }
        return;
    }

    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            long long v = seed[i][j] % mod;
            if (v < 0) {
                v += mod;
            }
            base[i][j] = v;
            acc[i][j] = (i == j) ? (1 % mod) : 0;
        }
    }

    while (power > 0) {
        if (power & 1ULL) {
            for (i = 0; i < 3; ++i) {
                unsigned long rem = 3, off = 0;
                while (rem > 0) {
                    unsigned long vl = __riscv_vsetvl_e64m1(rem);
                    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
                    for (k = 0; k < 3; ++k) {
                        long long a = acc[i][k];
                        vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)&base[k][off], vl);
                        vint64m1_t vprod = __riscv_vmul_vx_i64m1(vb, (int64_t)a, vl);
                        vprod = __riscv_vrem_vx_i64m1(vprod, (int64_t)mod, vl);
                        vsum = __riscv_vadd_vv_i64m1(vsum, vprod, vl);
                        vsum = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                    }
                    vsum = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                    vsum = __riscv_vadd_vx_i64m1(vsum, (int64_t)mod, vl);
                    vsum = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                    __riscv_vse64_v_i64m1((int64_t *)&tmp[i][off], vsum, vl);
                    off += vl;
                    rem -= vl;
                }
            }

            for (i = 0; i < 3; ++i) {
                unsigned long rem = 3, off = 0;
                while (rem > 0) {
                    unsigned long vl = __riscv_vsetvl_e64m1(rem);
                    vint64m1_t vt = __riscv_vle64_v_i64m1((const int64_t *)&tmp[i][off], vl);
                    __riscv_vse64_v_i64m1((int64_t *)&acc[i][off], vt, vl);
                    off += vl;
                    rem -= vl;
                }
            }
        }

        for (i = 0; i < 3; ++i) {
            unsigned long rem = 3, off = 0;
            while (rem > 0) {
                unsigned long vl = __riscv_vsetvl_e64m1(rem);
                vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
                for (k = 0; k < 3; ++k) {
                    long long a = base[i][k];
                    vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)&base[k][off], vl);
                    vint64m1_t vprod = __riscv_vmul_vx_i64m1(vb, (int64_t)a, vl);
                    vprod = __riscv_vrem_vx_i64m1(vprod, (int64_t)mod, vl);
                    vsum = __riscv_vadd_vv_i64m1(vsum, vprod, vl);
                    vsum = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                }
                vsum = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                vsum = __riscv_vadd_vx_i64m1(vsum, (int64_t)mod, vl);
                vsum = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                __riscv_vse64_v_i64m1((int64_t *)&tmp[i][off], vsum, vl);
                off += vl;
                rem -= vl;
            }
        }

        for (i = 0; i < 3; ++i) {
            unsigned long rem = 3, off = 0;
            while (rem > 0) {
                unsigned long vl = __riscv_vsetvl_e64m1(rem);
                vint64m1_t vt = __riscv_vle64_v_i64m1((const int64_t *)&tmp[i][off], vl);
                __riscv_vse64_v_i64m1((int64_t *)&base[i][off], vt, vl);
                off += vl;
                rem -= vl;
            }
        }

        power >>= 1;
    }

    for (i = 0; i < 3; ++i) {
        unsigned long rem = 3, off = 0;
        while (rem > 0) {
            unsigned long vl = __riscv_vsetvl_e64m1(rem);
            vint64m1_t va = __riscv_vle64_v_i64m1((const int64_t *)&acc[i][off], vl);
            __riscv_vse64_v_i64m1((int64_t *)&out[i][off], va, vl);
            off += vl;
            rem -= vl;
        }
    }
}
