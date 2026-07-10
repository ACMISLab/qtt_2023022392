/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2983
 * Dataset record id: teacher::codenet_6e8561470e58c1d9_variant_b::grounded_direct_v1
 * sample_id: codenet_6e8561470e58c1d9_variant_b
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
void apply_matrix_power_to_vector_mod(
    int n,
    long long steps,
    long long mod,
    const long long base[n][n],
    const long long input[n],
    long long output[n],
    long long power[n][n],
    long long scratch_mat[n][n],
    long long scratch_vec[n]
) {
    int i;
    int j;
    int k;
    const int block = 8;

    if (n <= 0 || mod == 0) {
        return;
    }
    if (mod < 0) {
        mod = -mod;
    }

    i = 0;
    while (i < n) {
        long long v = input[i] % mod;
        if (v < 0) {
            v += mod;
        }
        output[i] = v;
        i++;
    }

    i = 0;
    while (i < n) {
        j = 0;
        while (j < n) {
            long long v = base[i][j] % mod;
            if (v < 0) {
                v += mod;
            }
            power[i][j] = v;
            j++;
        }
        i++;
    }

    while (steps > 0) {
        if ((steps & 1LL) != 0) {
            i = 0;
            while (i < n) {
                long long acc = 0;
                j = 0;
                while (j < n) {
                    acc = (acc + (power[i][j] * output[j]) % mod) % mod;
                    j++;
                }
                scratch_vec[i] = acc;
                i++;
            }

            i = 0;
            while (i < n) {
                output[i] = scratch_vec[i];
                i++;
            }
        }

        steps >>= 1;
        if (steps == 0) {
            break;
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                scratch_mat[i][j] = 0;
                j++;
            }
            i++;
        }

        i = 0;
        while (i < n) {
            int i_end = i + block;
            if (i_end > n) {
                i_end = n;
            }

            j = 0;
            while (j < n) {
                int j_end = j + block;
                if (j_end > n) {
                    j_end = n;
                }

                k = 0;
                while (k < n) {
                    int k_end = k + block;
                    int ii;
                    int jj;
                    int kk;

                    if (k_end > n) {
                        k_end = n;
                    }

                    ii = i;
                    while (ii < i_end) {
                        jj = j;
                        while (jj < j_end) {
                            long long acc = scratch_mat[ii][jj];
                            kk = k;
                            while (kk < k_end) {
                                acc = (acc + (power[ii][kk] * power[kk][jj]) % mod) % mod;
                                kk++;
                            }
                            scratch_mat[ii][jj] = acc;
                            jj++;
                        }
                        ii++;
                    }

                    k += block;
                }

                j += block;
            }

            i += block;
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                power[i][j] = scratch_mat[i][j];
                j++;
            }
            i++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_matrix_power_to_vector_mod(int n, long long steps, long long mod, const long long base[n][n], const long long input[n], long long output[n], long long power[n][n], long long scratch_mat[n][n], long long scratch_vec[n])
{
    const int block = 8;

    if (n <= 0 || mod == 0) {
        return;
    }
    if (mod < 0) {
        mod = -mod;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(input + i), vl);
        v = __riscv_vrem_vx_i64m1(v, mod, vl);
        vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(v, 0, vl);
        v = __riscv_vadd_vx_i64m1_m(mneg, v, mod, vl);
        __riscv_vse64_v_i64m1((int64_t *)(output + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(base[i] + j), vl);
            v = __riscv_vrem_vx_i64m1(v, mod, vl);
            vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(v, 0, vl);
            v = __riscv_vadd_vx_i64m1_m(mneg, v, mod, vl);
            __riscv_vse64_v_i64m1((int64_t *)(power[i] + j), v, vl);
            j += (int)vl;
        }
    }

    const ptrdiff_t stride64 = (ptrdiff_t)sizeof(int64_t);

    while (steps > 0) {
        if ((steps & 1LL) != 0) {
            const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
            const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);

            for (int i = 0; i < n; ++i) {
                vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

                for (int j = 0; j < n; j += (int)vlmax) {
                    size_t rem = (size_t)(n - j);
                    size_t chunk = rem < vlmax ? rem : vlmax;
                    vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, chunk, vlmax);

                    const vint64m1_t vrow =
                        __riscv_vlse64_v_i64m1_m(m, (const int64_t *)(power[i] + j), stride64, vlmax);
                    const vint64m1_t vout =
                        __riscv_vlse64_v_i64m1_m(m, (const int64_t *)(output + j), stride64, vlmax);

                    vint64m1_t vprod = __riscv_vmul_vv_i64m1(vrow, vout, vlmax);
                    vprod = __riscv_vrem_vx_i64m1(vprod, mod, vlmax);
                    vacc = __riscv_vadd_vv_i64m1_m(m, vacc, vprod, vlmax);
                    vacc = __riscv_vrem_vx_i64m1(vacc, mod, vlmax);
                }

                const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
                const vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
                long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
                acc %= mod;
                scratch_vec[i] = acc;
            }

            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(scratch_vec + i), vl);
                __riscv_vse64_v_i64m1((int64_t *)(output + i), v, vl);
                i += (int)vl;
            }
        }

        steps >>= 1;
        if (steps == 0) {
            break;
        }

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(scratch_mat[i] + j), vzero, vl);
                j += (int)vl;
            }
        }

        for (int i = 0; i < n; i += block) {
            int i_end = i + block;
            if (i_end > n) {
                i_end = n;
            }

            for (int j = 0; j < n; j += block) {
                int j_end = j + block;
                if (j_end > n) {
                    j_end = n;
                }

                for (int k = 0; k < n; k += block) {
                    int k_end = k + block;
                    if (k_end > n) {
                        k_end = n;
                    }

                    for (int ii = i; ii < i_end; ++ii) {
                        for (int kk = k; kk < k_end; ++kk) {
                            const long long aik = power[ii][kk];
                            if (aik == 0) {
                                continue;
                            }

                            int jj = j;
                            while (jj < j_end) {
                                size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - jj));
                                vint64m1_t vacc =
                                    __riscv_vle64_v_i64m1((const int64_t *)(scratch_mat[ii] + jj), vl);
                                vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)(power[kk] + jj), vl);

                                vint64m1_t vprod = __riscv_vmul_vx_i64m1(vb, aik, vl);
                                vprod = __riscv_vrem_vx_i64m1(vprod, mod, vl);
                                vacc = __riscv_vadd_vv_i64m1(vacc, vprod, vl);
                                vacc = __riscv_vrem_vx_i64m1(vacc, mod, vl);

                                __riscv_vse64_v_i64m1((int64_t *)(scratch_mat[ii] + jj), vacc, vl);
                                jj += (int)vl;
                            }
                        }
                    }
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(scratch_mat[i] + j), vl);
                __riscv_vse64_v_i64m1((int64_t *)(power[i] + j), v, vl);
                j += (int)vl;
            }
        }
    }
}
