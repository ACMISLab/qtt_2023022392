/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3648
 * Dataset record id: teacher::codenet_8bc541fe92907baf_variant_b::grounded_direct_v1
 * sample_id: codenet_8bc541fe92907baf_variant_b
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
void matrix_power_mod_block(const long long *base, int n, unsigned int exponent, long long mod, long long *out) {
    if (base == 0 || out == 0 || n <= 0 || mod <= 0) {
        return;
    }

    long long res[n * n];
    long long cur[n * n];
    long long tmp[n * n];

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int idx = i * n + j;
            res[idx] = (i == j) ? (1 % mod) : 0;
            long long v = base[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            cur[idx] = v;
        }
    }

    while (exponent != 0U) {
        if ((exponent & 1U) != 0U) {
            for (int i = 0; i < n * n; ++i) {
                tmp[i] = 0;
            }

            for (int ii = 0; ii < n; ii += 4) {
                int i_end = ii + 4;
                if (i_end > n) i_end = n;
                for (int kk = 0; kk < n; kk += 4) {
                    int k_end = kk + 4;
                    if (k_end > n) k_end = n;
                    for (int jj = 0; jj < n; jj += 4) {
                        int j_end = jj + 4;
                        if (j_end > n) j_end = n;

                        for (int i = ii; i < i_end; ++i) {
                            int row = i * n;
                            for (int k = kk; k < k_end; ++k) {
                                long long left = res[row + k];
                                if (left == 0) continue;
                                int krow = k * n;
                                for (int j = jj; j < j_end; ++j) {
                                    long long sum = tmp[row + j] + left * cur[krow + j];
                                    sum %= mod;
                                    if (sum < 0) sum += mod;
                                    tmp[row + j] = sum;
                                }
                            }
                        }
                    }
                }
            }

            for (int i = 0; i < n * n; ++i) {
                res[i] = tmp[i];
            }
        }

        exponent >>= 1U;
        if (exponent == 0U) {
            break;
        }

        for (int i = 0; i < n * n; ++i) {
            tmp[i] = 0;
        }

        for (int ii = 0; ii < n; ii += 4) {
            int i_end = ii + 4;
            if (i_end > n) i_end = n;
            for (int kk = 0; kk < n; kk += 4) {
                int k_end = kk + 4;
                if (k_end > n) k_end = n;
                for (int jj = 0; jj < n; jj += 4) {
                    int j_end = jj + 4;
                    if (j_end > n) j_end = n;

                    for (int i = ii; i < i_end; ++i) {
                        int row = i * n;
                        for (int k = kk; k < k_end; ++k) {
                            long long left = cur[row + k];
                            if (left == 0) continue;
                            int krow = k * n;
                            for (int j = jj; j < j_end; ++j) {
                                long long sum = tmp[row + j] + left * cur[krow + j];
                                sum %= mod;
                                if (sum < 0) sum += mod;
                                tmp[row + j] = sum;
                            }
                        }
                    }
                }
            }
        }

        for (int i = 0; i < n * n; ++i) {
            cur[i] = tmp[i];
        }
    }

    for (int i = 0; i < n * n; ++i) {
        out[i] = res[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_mod_block(const long long *base, int n, unsigned int exponent, long long mod, long long *out)
{
    if (base == 0 || out == 0 || n <= 0 || mod <= 0) {
        return;
    }

    int n2 = n * n;
    long long res[n2];
    long long cur[n2];
    long long tmp[n2];

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int idx = row + j;
            res[idx] = (i == j) ? (1 % mod) : 0;
            long long v = base[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            cur[idx] = v;
        }
    }

    while (exponent != 0U) {
        if ((exponent & 1U) != 0U) {
            for (int p = 0; p < n2; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n2 - p));
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(tmp + p), vzero, vl);
                p += (int)vl;
            }

            for (int ii = 0; ii < n; ii += 4) {
                int i_end = ii + 4;
                if (i_end > n) i_end = n;
                for (int kk = 0; kk < n; kk += 4) {
                    int k_end = kk + 4;
                    if (k_end > n) k_end = n;
                    for (int jj = 0; jj < n; jj += 4) {
                        int j_end = jj + 4;
                        if (j_end > n) j_end = n;

                        for (int i = ii; i < i_end; ++i) {
                            int row = i * n;
                            for (int k = kk; k < k_end; ++k) {
                                long long left = res[row + k];
                                if (left == 0) continue;
                                int krow = k * n;

                                for (int j = jj; j < j_end; ) {
                                    size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - j));
                                    vint64m1_t vtmp = __riscv_vle64_v_i64m1((const int64_t *)(tmp + row + j), vl);
                                    vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)(cur + krow + j), vl);
                                    vint64m1_t vprod = __riscv_vmul_vx_i64m1(vcur, (int64_t)left, vl);
                                    vint64m1_t vsum = __riscv_vadd_vv_i64m1(vtmp, vprod, vl);

                                    vint64m1_t vnew = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                                    vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vnew, 0, vl);
                                    vnew = __riscv_vadd_vx_i64m1_m(mneg, vnew, (int64_t)mod, vl);
                                    __riscv_vse64_v_i64m1((int64_t *)(tmp + row + j), vnew, vl);
                                    j += (int)vl;
                                }
                            }
                        }
                    }
                }
            }

            for (int p = 0; p < n2; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n2 - p));
                vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(tmp + p), vl);
                __riscv_vse64_v_i64m1((int64_t *)(res + p), v, vl);
                p += (int)vl;
            }
        }

        exponent >>= 1U;
        if (exponent == 0U) {
            break;
        }

        for (int p = 0; p < n2; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n2 - p));
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(tmp + p), vzero, vl);
            p += (int)vl;
        }

        for (int ii = 0; ii < n; ii += 4) {
            int i_end = ii + 4;
            if (i_end > n) i_end = n;
            for (int kk = 0; kk < n; kk += 4) {
                int k_end = kk + 4;
                if (k_end > n) k_end = n;
                for (int jj = 0; jj < n; jj += 4) {
                    int j_end = jj + 4;
                    if (j_end > n) j_end = n;

                    for (int i = ii; i < i_end; ++i) {
                        int row = i * n;
                        for (int k = kk; k < k_end; ++k) {
                            long long left = cur[row + k];
                            if (left == 0) continue;
                            int krow = k * n;

                            for (int j = jj; j < j_end; ) {
                                size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - j));
                                vint64m1_t vtmp = __riscv_vle64_v_i64m1((const int64_t *)(tmp + row + j), vl);
                                vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)(cur + krow + j), vl);
                                vint64m1_t vprod = __riscv_vmul_vx_i64m1(vcur, (int64_t)left, vl);
                                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vtmp, vprod, vl);

                                vint64m1_t vnew = __riscv_vrem_vx_i64m1(vsum, (int64_t)mod, vl);
                                vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vnew, 0, vl);
                                vnew = __riscv_vadd_vx_i64m1_m(mneg, vnew, (int64_t)mod, vl);
                                __riscv_vse64_v_i64m1((int64_t *)(tmp + row + j), vnew, vl);
                                j += (int)vl;
                            }
                        }
                    }
                }
            }
        }

        for (int p = 0; p < n2; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n2 - p));
            vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(tmp + p), vl);
            __riscv_vse64_v_i64m1((int64_t *)(cur + p), v, vl);
            p += (int)vl;
        }
    }

    for (int p = 0; p < n2; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n2 - p));
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(res + p), vl);
        __riscv_vse64_v_i64m1((int64_t *)(out + p), v, vl);
        p += (int)vl;
    }
}
