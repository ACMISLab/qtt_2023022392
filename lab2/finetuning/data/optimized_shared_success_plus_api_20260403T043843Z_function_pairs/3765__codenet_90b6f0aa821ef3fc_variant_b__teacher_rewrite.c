/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3765
 * Dataset record id: teacher::codenet_90b6f0aa821ef3fc_variant_b::grounded_direct_v1
 * sample_id: codenet_90b6f0aa821ef3fc_variant_b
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
void matrix_binary_power_mod(const int *matrix, int *result, int *base, int *scratch, int n, unsigned int power, int mod) {
    if (!matrix || !result || !base || !scratch || n <= 0 || mod <= 0) {
        return;
    }

    int total = n * n;
    int idx = 0;
    while (idx < total) {
        int v = matrix[idx] % mod;
        if (v < 0) {
            v += mod;
        }
        base[idx] = v;
        result[idx] = 0;
        idx++;
    }

    idx = 0;
    while (idx < n) {
        result[idx * n + idx] = 1 % mod;
        idx++;
    }

    while (power) {
        if (power & 1U) {
            int i = 0;
            while (i < n) {
                int jb = 0;
                while (jb < n) {
                    int j_end = jb + 4;
                    if (j_end > n) {
                        j_end = n;
                    }
                    int j = jb;
                    while (j < j_end) {
                        long long sum = 0;
                        int k = 0;
                        while (k < n) {
                            sum += (long long)result[i * n + k] * base[k * n + j];
                            sum %= mod;
                            k++;
                        }
                        int cell = (int)(sum % mod);
                        if (cell < 0) {
                            cell += mod;
                        }
                        scratch[i * n + j] = cell;
                        j++;
                    }
                    jb += 4;
                }
                i++;
            }

            idx = 0;
            while (idx < total) {
                result[idx] = scratch[idx];
                idx++;
            }
        }

        power >>= 1U;
        if (power) {
            int i = 0;
            while (i < n) {
                int jb = 0;
                while (jb < n) {
                    int j_end = jb + 4;
                    if (j_end > n) {
                        j_end = n;
                    }
                    int j = jb;
                    while (j < j_end) {
                        long long sum = 0;
                        int k = 0;
                        while (k < n) {
                            sum += (long long)base[i * n + k] * base[k * n + j];
                            sum %= mod;
                            k++;
                        }
                        int cell = (int)(sum % mod);
                        if (cell < 0) {
                            cell += mod;
                        }
                        scratch[i * n + j] = cell;
                        j++;
                    }
                    jb += 4;
                }
                i++;
            }

            idx = 0;
            while (idx < total) {
                base[idx] = scratch[idx];
                idx++;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_binary_power_mod(const int *matrix, int *result, int *base, int *scratch, int n, unsigned int power, int mod)
{
    if (!matrix || !result || !base || !scratch || n <= 0 || mod <= 0) {
        return;
    }

    const int total = n * n;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vm = __riscv_vle32_v_i32m1(matrix + idx, vl);
        vint32m1_t vb = __riscv_vrem_vx_i32m1(vm, mod, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vb, 0, vl);
        vb = __riscv_vadd_vx_i32m1_m(mneg, vb, mod, vl);

        __riscv_vse32_v_i32m1(base + idx, vb, vl);
        __riscv_vse32_v_i32m1(result + idx, __riscv_vmv_v_x_i32m1(0, vl), vl);
        idx += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        result[i * n + i] = 1 % mod;
    }

    const int64_t mod64 = (int64_t)mod;

    while (power) {
        if (power & 1U) {
            for (int i = 0; i < n; ++i) {
                const int row_off = i * n;
                for (int j = 0; j < n;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                    for (int k = 0; k < n; ++k) {
                        const int a = result[row_off + k];
                        if (a) {
                            const int brow_off = k * n;
                            const vint32m1_t vb32 = __riscv_vle32_v_i32m1(base + brow_off + j, vl);
                            const vint64m2_t vb64 = __riscv_vsext_vf2_i64m2(vb32, vl);
                            const vint64m2_t va64 = __riscv_vmv_v_x_i64m2((int64_t)a, vl);
                            const vint64m2_t vprod = __riscv_vmul_vv_i64m2(vb64, va64, vl);
                            vsum = __riscv_vadd_vv_i64m2(vsum, vprod, vl);
                            vsum = __riscv_vrem_vx_i64m2(vsum, mod64, vl);
                        }
                    }

                    const vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(vsum, vl);
                    __riscv_vse32_v_i32m1(scratch + row_off + j, vout, vl);
                    j += (int)vl;
                }
            }

            idx = 0;
            while (idx < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
                vint32m1_t vs = __riscv_vle32_v_i32m1(scratch + idx, vl);
                __riscv_vse32_v_i32m1(result + idx, vs, vl);
                idx += (int)vl;
            }
        }

        power >>= 1U;
        if (power) {
            for (int i = 0; i < n; ++i) {
                const int row_off = i * n;
                for (int j = 0; j < n;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                    for (int k = 0; k < n; ++k) {
                        const int a = base[row_off + k];
                        if (a) {
                            const int brow_off = k * n;
                            const vint32m1_t vb32 = __riscv_vle32_v_i32m1(base + brow_off + j, vl);
                            const vint64m2_t vb64 = __riscv_vsext_vf2_i64m2(vb32, vl);
                            const vint64m2_t va64 = __riscv_vmv_v_x_i64m2((int64_t)a, vl);
                            const vint64m2_t vprod = __riscv_vmul_vv_i64m2(vb64, va64, vl);
                            vsum = __riscv_vadd_vv_i64m2(vsum, vprod, vl);
                            vsum = __riscv_vrem_vx_i64m2(vsum, mod64, vl);
                        }
                    }

                    const vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(vsum, vl);
                    __riscv_vse32_v_i32m1(scratch + row_off + j, vout, vl);
                    j += (int)vl;
                }
            }

            idx = 0;
            while (idx < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
                vint32m1_t vs = __riscv_vle32_v_i32m1(scratch + idx, vl);
                __riscv_vse32_v_i32m1(base + idx, vs, vl);
                idx += (int)vl;
            }
        }
    }
}
