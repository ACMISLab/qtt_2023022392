/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1926
 * Dataset record id: teacher::codenet_451c2777bdda7f18_variant_b::grounded_direct_v1
 * sample_id: codenet_451c2777bdda7f18_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void apply_matrix_power_to_vector(int n, int exp, int mod, const int base[n][n], const int input[n], int output[n]) {
    int acc[n][n];
    int power[n][n];
    int temp[n][n];
    int i, j, k;

    if (n <= 0) {
        return;
    }
    if (exp < 0) {
        exp = 0;
    }
    if (mod == 1) {
        i = 0;
        while (i < n) {
            output[i] = 0;
            i++;
        }
        return;
    }

    i = 0;
    while (i < n) {
        j = 0;
        while (j < n) {
            acc[i][j] = (i == j) ? 1 : 0;
            power[i][j] = base[i][j];
            if (mod > 1) {
                int v = power[i][j] % mod;
                if (v < 0) {
                    v += mod;
                }
                power[i][j] = v;
                acc[i][j] %= mod;
            }
            j++;
        }
        i++;
    }

    while (exp > 0) {
        if (exp & 1) {
            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    long long sum = 0;
                    k = 0;
                    while (k < n) {
                        sum += (long long)acc[i][k] * power[k][j];
                        k++;
                    }
                    if (mod > 1) {
                        sum %= mod;
                        if (sum < 0) {
                            sum += mod;
                        }
                    }
                    temp[i][j] = (int)sum;
                    j++;
                }
                i++;
            }

            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    acc[i][j] = temp[i][j];
                    j++;
                }
                i++;
            }
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                long long sum = 0;
                k = 0;
                while (k < n) {
                    sum += (long long)power[i][k] * power[k][j];
                    k++;
                }
                if (mod > 1) {
                    sum %= mod;
                    if (sum < 0) {
                        sum += mod;
                    }
                }
                temp[i][j] = (int)sum;
                j++;
            }
            i++;
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                power[i][j] = temp[i][j];
                j++;
            }
            i++;
        }

        exp /= 2;
    }

    i = 0;
    while (i < n) {
        long long sum = 0;
        j = 0;
        while (j < n) {
            sum += (long long)acc[i][j] * input[j];
            j++;
        }
        if (mod > 1) {
            sum %= mod;
            if (sum < 0) {
                sum += mod;
            }
        }
        output[i] = (int)sum;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_matrix_power_to_vector(int n, int exp, int mod, const int base[n][n], const int input[n], int output[n]) {
    int acc[n][n];
    int power[n][n];
    int temp[n][n];
    int i, j, k;

    if (n <= 0) {
        return;
    }
    if (exp < 0) {
        exp = 0;
    }
    if (mod == 1) {
        i = 0;
        while (i < n) {
            size_t rem = (size_t)(n - i);
            size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&output[i], vz, vl);
            i += (int)vl;
        }
        return;
    }

    i = 0;
    while (i < n) {
        j = 0;
        while (j < n) {
            size_t rem = (size_t)(n - j);
            size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vbase = __riscv_vle32_v_i32m1(&base[i][j], vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&acc[i][j], vzero, vl);
            if (mod > 1) {
                vint32m1_t vmod = __riscv_vrem_vx_i32m1(vbase, (int32_t)mod, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vmod, 0, vl);
                vint32m1_t vmod_add = __riscv_vadd_vx_i32m1(vmod, (int32_t)mod, vl);
                vbase = __riscv_vmerge_vvm_i32m1(vmod, vmod_add, mneg, vl);
            }
            __riscv_vse32_v_i32m1(&power[i][j], vbase, vl);
            j += (int)vl;
        }
        acc[i][i] = (mod > 1) ? (1 % mod) : 1;
        i++;
    }

    while (exp > 0) {
        if (exp & 1) {
            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    size_t rem = (size_t)(n - j);
                    size_t vl = __riscv_vsetvl_e32m1(rem);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                    k = 0;
                    while (k < n) {
                        int aik = acc[i][k];
                        vint32m1_t vp = __riscv_vle32_v_i32m1(&power[k][j], vl);
                        vint32m1_t vprod = __riscv_vmul_vx_i32m1(vp, aik, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
                        k++;
                    }
                    if (mod > 1) {
                        vint32m1_t vmod = __riscv_vrem_vx_i32m1(vacc, (int32_t)mod, vl);
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vmod, 0, vl);
                        vint32m1_t vmod_add = __riscv_vadd_vx_i32m1(vmod, (int32_t)mod, vl);
                        vacc = __riscv_vmerge_vvm_i32m1(vmod, vmod_add, mneg, vl);
                    }
                    __riscv_vse32_v_i32m1(&temp[i][j], vacc, vl);
                    j += (int)vl;
                }
                i++;
            }

            i = 0;
            while (i < n) {
                j = 0;
                while (j < n) {
                    size_t rem = (size_t)(n - j);
                    size_t vl = __riscv_vsetvl_e32m1(rem);
                    vint32m1_t vt = __riscv_vle32_v_i32m1(&temp[i][j], vl);
                    __riscv_vse32_v_i32m1(&acc[i][j], vt, vl);
                    j += (int)vl;
                }
                i++;
            }
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                size_t rem = (size_t)(n - j);
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t vpsum = __riscv_vmv_v_x_i32m1(0, vl);
                k = 0;
                while (k < n) {
                    int pik = power[i][k];
                    vint32m1_t vpk = __riscv_vle32_v_i32m1(&power[k][j], vl);
                    vint32m1_t vprod = __riscv_vmul_vx_i32m1(vpk, pik, vl);
                    vpsum = __riscv_vadd_vv_i32m1(vpsum, vprod, vl);
                    k++;
                }
                if (mod > 1) {
                    vint32m1_t vmod = __riscv_vrem_vx_i32m1(vpsum, (int32_t)mod, vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vmod, 0, vl);
                    vint32m1_t vmod_add = __riscv_vadd_vx_i32m1(vmod, (int32_t)mod, vl);
                    vpsum = __riscv_vmerge_vvm_i32m1(vmod, vmod_add, mneg, vl);
                }
                __riscv_vse32_v_i32m1(&temp[i][j], vpsum, vl);
                j += (int)vl;
            }
            i++;
        }

        i = 0;
        while (i < n) {
            j = 0;
            while (j < n) {
                size_t rem = (size_t)(n - j);
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t vt = __riscv_vle32_v_i32m1(&temp[i][j], vl);
                __riscv_vse32_v_i32m1(&power[i][j], vt, vl);
                j += (int)vl;
            }
            i++;
        }

        exp /= 2;
    }

    i = 0;
    while (i < n) {
        long long sum = 0;
        j = 0;
        while (j < n) {
            sum += (long long)acc[i][j] * input[j];
            j++;
        }
        if (mod > 1) {
            sum %= mod;
            if (sum < 0) {
                sum += mod;
            }
        }
        output[i] = (int)sum;
        i++;
    }
}
