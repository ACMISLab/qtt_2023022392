/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3838
 * Dataset record id: teacher::codenet_93263b2cf20fa9cc_variant_b::grounded_direct_v1
 * sample_id: codenet_93263b2cf20fa9cc_variant_b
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
void matrix_power_mod_blocked(const int *base, int *result, int *power, int *buffer, int n, unsigned int exponent, int mod) {
    if (n <= 0 || mod <= 0) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int v = base[row + j] % mod;
            if (v < 0) {
                v += mod;
            }
            power[row + j] = v;
            result[row + j] = (i == j) ? (1 % mod) : 0;
        }
    }

    while (exponent > 0) {
        if (exponent & 1u) {
            for (int idx = 0; idx < n * n; ++idx) {
                buffer[idx] = 0;
            }

            for (int ii = 0; ii < n; ii += 16) {
                int i_end = ii + 16;
                if (i_end > n) {
                    i_end = n;
                }
                for (int kk = 0; kk < n; kk += 16) {
                    int k_end = kk + 16;
                    if (k_end > n) {
                        k_end = n;
                    }
                    for (int jj = 0; jj < n; jj += 16) {
                        int j_end = jj + 16;
                        if (j_end > n) {
                            j_end = n;
                        }
                        for (int i = ii; i < i_end; ++i) {
                            int irow = i * n;
                            for (int k = kk; k < k_end; ++k) {
                                long long left_val = result[irow + k];
                                if (left_val == 0) {
                                    continue;
                                }
                                int krow = k * n;
                                for (int j = jj; j < j_end; ++j) {
                                    long long acc = buffer[irow + j] + left_val * (long long)power[krow + j];
                                    buffer[irow + j] = (int)(acc % mod);
                                }
                            }
                        }
                    }
                }
            }

            for (int idx = 0; idx < n * n; ++idx) {
                result[idx] = buffer[idx];
            }
        }

        exponent >>= 1u;
        if (exponent == 0) {
            break;
        }

        for (int idx = 0; idx < n * n; ++idx) {
            buffer[idx] = 0;
        }

        for (int ii = 0; ii < n; ii += 16) {
            int i_end = ii + 16;
            if (i_end > n) {
                i_end = n;
            }
            for (int kk = 0; kk < n; kk += 16) {
                int k_end = kk + 16;
                if (k_end > n) {
                    k_end = n;
                }
                for (int jj = 0; jj < n; jj += 16) {
                    int j_end = jj + 16;
                    if (j_end > n) {
                        j_end = n;
                    }
                    for (int i = ii; i < i_end; ++i) {
                        int irow = i * n;
                        for (int k = kk; k < k_end; ++k) {
                            long long left_val = power[irow + k];
                            if (left_val == 0) {
                                continue;
                            }
                            int krow = k * n;
                            for (int j = jj; j < j_end; ++j) {
                                long long acc = buffer[irow + j] + left_val * (long long)power[krow + j];
                                buffer[irow + j] = (int)(acc % mod);
                            }
                        }
                    }
                }
            }
        }

        for (int idx = 0; idx < n * n; ++idx) {
            power[idx] = buffer[idx];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_mod_blocked(const int *base, int *result, int *power, int *buffer, int n, unsigned int exponent, int mod)
{
    if (n <= 0 || mod <= 0) {
        return;
    }

    const int one_mod = 1 % mod;
    const int32_t mod32 = (int32_t)mod;
    const int64_t mod64 = (int64_t)mod;

    for (int i = 0; i < n; ++i) {
        const int row = i * n;
        for (int j = 0; j < n; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            const vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)(base + row + j), vl);
            vint32m1_t vpow = __riscv_vrem_vx_i32m1(vbase, mod32, vl);
            const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vpow, 0, vl);
            vpow = __riscv_vadd_vx_i32m1_m(mneg, vpow, mod32, vl);
            __riscv_vse32_v_i32m1((int32_t *)(power + row + j), vpow, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vint32m1_t vcol =
                __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), j, vl);
            const vbool32_t mid = __riscv_vmseq_vx_i32m1_b32(vcol, i, vl);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vres = __riscv_vmerge_vxm_i32m1(vzero, one_mod, mid, vl);
            __riscv_vse32_v_i32m1((int32_t *)(result + row + j), vres, vl);

            j += (int)vl;
        }
    }

    const int total = n * n;

    while (exponent > 0) {
        if (exponent & 1u) {
            for (int idx = 0; idx < total; ) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(buffer + idx), vzero, vl);
                idx += (int)vl;
            }

            for (int ii = 0; ii < n; ii += 16) {
                int i_end = ii + 16;
                if (i_end > n) i_end = n;
                for (int kk = 0; kk < n; kk += 16) {
                    int k_end = kk + 16;
                    if (k_end > n) k_end = n;
                    for (int jj = 0; jj < n; jj += 16) {
                        int j_end = jj + 16;
                        if (j_end > n) j_end = n;

                        for (int i = ii; i < i_end; ++i) {
                            const int irow = i * n;
                            int *buf_row = buffer + irow;
                            const int *left_row = result + irow;

                            for (int k = kk; k < k_end; ++k) {
                                const int left32 = left_row[k];
                                if (left32 == 0) {
                                    continue;
                                }
                                const int64_t left = (int64_t)left32;
                                const int *right_row = power + k * n;

                                for (int j = jj; j < j_end; ) {
                                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

                                    const vint32m1_t vbuf32 =
                                        __riscv_vle32_v_i32m1((const int32_t *)(buf_row + j), vl);
                                    const vint32m1_t vright32 =
                                        __riscv_vle32_v_i32m1((const int32_t *)(right_row + j), vl);

                                    const vint64m2_t vbuf64 = __riscv_vwadd_vx_i64m2(vbuf32, 0, vl);
                                    const vint64m2_t vright64 = __riscv_vwadd_vx_i64m2(vright32, 0, vl);
                                    const vint64m2_t vmul64 = __riscv_vmul_vx_i64m2(vright64, left, vl);
                                    const vint64m2_t vsum64 = __riscv_vadd_vv_i64m2(vbuf64, vmul64, vl);
                                    vint64m2_t vmod64 = __riscv_vrem_vx_i64m2(vsum64, mod64, vl);
                                    const vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vmod64, 0, vl);
                                    vmod64 = __riscv_vadd_vx_i64m2_m(mneg, vmod64, mod64, vl);
                                    const vint32m1_t vout32 = __riscv_vncvt_x_x_w_i32m1(vmod64, vl);
                                    __riscv_vse32_v_i32m1((int32_t *)(buf_row + j), vout32, vl);

                                    j += (int)vl;
                                }
                            }
                        }
                    }
                }
            }

            for (int idx = 0; idx < total; ) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
                const vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(buffer + idx), vl);
                __riscv_vse32_v_i32m1((int32_t *)(result + idx), vsrc, vl);
                idx += (int)vl;
            }
        }

        exponent >>= 1u;
        if (exponent == 0) {
            break;
        }

        for (int idx = 0; idx < total; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(buffer + idx), vzero, vl);
            idx += (int)vl;
        }

        for (int ii = 0; ii < n; ii += 16) {
            int i_end = ii + 16;
            if (i_end > n) i_end = n;
            for (int kk = 0; kk < n; kk += 16) {
                int k_end = kk + 16;
                if (k_end > n) k_end = n;
                for (int jj = 0; jj < n; jj += 16) {
                    int j_end = jj + 16;
                    if (j_end > n) j_end = n;

                    for (int i = ii; i < i_end; ++i) {
                        const int irow = i * n;
                        int *buf_row = buffer + irow;
                        const int *left_row = power + irow;

                        for (int k = kk; k < k_end; ++k) {
                            const int left32 = left_row[k];
                            if (left32 == 0) {
                                continue;
                            }
                            const int64_t left = (int64_t)left32;
                            const int *right_row = power + k * n;

                            for (int j = jj; j < j_end; ) {
                                const size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

                                const vint32m1_t vbuf32 =
                                    __riscv_vle32_v_i32m1((const int32_t *)(buf_row + j), vl);
                                const vint32m1_t vright32 =
                                    __riscv_vle32_v_i32m1((const int32_t *)(right_row + j), vl);

                                const vint64m2_t vbuf64 = __riscv_vwadd_vx_i64m2(vbuf32, 0, vl);
                                const vint64m2_t vright64 = __riscv_vwadd_vx_i64m2(vright32, 0, vl);
                                const vint64m2_t vmul64 = __riscv_vmul_vx_i64m2(vright64, left, vl);
                                const vint64m2_t vsum64 = __riscv_vadd_vv_i64m2(vbuf64, vmul64, vl);
                                vint64m2_t vmod64 = __riscv_vrem_vx_i64m2(vsum64, mod64, vl);
                                const vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vmod64, 0, vl);
                                vmod64 = __riscv_vadd_vx_i64m2_m(mneg, vmod64, mod64, vl);
                                const vint32m1_t vout32 = __riscv_vncvt_x_x_w_i32m1(vmod64, vl);
                                __riscv_vse32_v_i32m1((int32_t *)(buf_row + j), vout32, vl);

                                j += (int)vl;
                            }
                        }
                    }
                }
            }
        }

        for (int idx = 0; idx < total; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            const vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(buffer + idx), vl);
            __riscv_vse32_v_i32m1((int32_t *)(power + idx), vsrc, vl);
            idx += (int)vl;
        }
    }
}
