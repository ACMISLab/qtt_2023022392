/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5263
 * Dataset record id: teacher::codenet_d1117481083f22e9_variant_b::grounded_direct_v1
 * sample_id: codenet_d1117481083f22e9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void matrix_power_apply_vector(int n, unsigned int p, const long long a[n][n], const long long x[n], long long y[n]) {
    if (n <= 0) {
        return;
    }

    long long base[n][n];
    long long acc[n][n];
    long long tmp[n][n];

    int i = 0;
    while (i < n) {
        int j = 0;
        while (j < n) {
            base[i][j] = a[i][j];
            acc[i][j] = (i == j) ? 1LL : 0LL;
            j++;
        }
        i++;
    }

    while (p != 0U) {
        if ((p & 1U) != 0U) {
            i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    long long sum = 0;
                    int k = 0;
                    while (k < n) {
                        sum += acc[i][k] * base[k][j];
                        k++;
                    }
                    tmp[i][j] = sum;
                    j++;
                }
                i++;
            }

            i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    acc[i][j] = tmp[i][j];
                    j++;
                }
                i++;
            }
        }

        i = 0;
        while (i < n) {
            int j = 0;
            while (j < n) {
                long long sum = 0;
                int k = 0;
                while (k < n) {
                    sum += base[i][k] * base[k][j];
                    k++;
                }
                tmp[i][j] = sum;
                j++;
            }
            i++;
        }

        i = 0;
        while (i < n) {
            int j = 0;
            while (j < n) {
                base[i][j] = tmp[i][j];
                j++;
            }
            i++;
        }

        p >>= 1U;
    }

    i = 0;
    while (i < n) {
        long long sum = 0;
        int k = 0;
        while (k < n) {
            sum += acc[i][k] * x[k];
            k++;
        }
        y[i] = sum;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_apply_vector(int n, unsigned int p, const long long a[n][n], const long long x[n], long long y[n])
{
    if (n <= 0) {
        return;
    }

    int64_t base[n][n];
    int64_t acc[n][n];
    int64_t tmp[n][n];

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            base[i][j] = (int64_t)a[i][j];
            acc[i][j] = (i == j) ? 1 : 0;
        }
    }

    while (p != 0U) {
        if ((p & 1U) != 0U) {
            for (int i = 0; i < n; i++) {
                const int64_t *acc_row = acc[i];
                for (int j = 0; j < n;) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
                    for (int k = 0; k < n; k++) {
                        vint64m1_t vb = __riscv_vle64_v_i64m1(&base[k][j], vl);
                        vint64m1_t vprod = __riscv_vmul_vx_i64m1(vb, acc_row[k], vl);
                        vsum = __riscv_vadd_vv_i64m1(vsum, vprod, vl);
                    }
                    __riscv_vse64_v_i64m1(&tmp[i][j], vsum, vl);
                    j += (int)vl;
                }
            }

            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n;) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                    vint64m1_t v = __riscv_vle64_v_i64m1(&tmp[i][j], vl);
                    __riscv_vse64_v_i64m1(&acc[i][j], v, vl);
                    j += (int)vl;
                }
            }
        }

        for (int i = 0; i < n; i++) {
            const int64_t *base_row_i = base[i];
            for (int j = 0; j < n;) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
                for (int k = 0; k < n; k++) {
                    vint64m1_t vb = __riscv_vle64_v_i64m1(&base[k][j], vl);
                    vint64m1_t vprod = __riscv_vmul_vx_i64m1(vb, base_row_i[k], vl);
                    vsum = __riscv_vadd_vv_i64m1(vsum, vprod, vl);
                }
                __riscv_vse64_v_i64m1(&tmp[i][j], vsum, vl);
                j += (int)vl;
            }
        }

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n;) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vint64m1_t v = __riscv_vle64_v_i64m1(&tmp[i][j], vl);
                __riscv_vse64_v_i64m1(&base[i][j], v, vl);
                j += (int)vl;
            }
        }

        p >>= 1U;
    }

    const int64_t *xp = (const int64_t *)x;
    for (int i = 0; i < n; i++) {
        const int64_t *acc_row = acc[i];

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

        size_t k = 0;
        while (k < (size_t)n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)n - k);
            vint64m1_t vacc = __riscv_vle64_v_i64m1(&acc_row[k], vl);
            vint64m1_t vxv = __riscv_vle64_v_i64m1(&xp[k], vl);
            vint64m1_t vprod = __riscv_vmul_vv_i64m1(vacc, vxv, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vprod, vl);
            k += vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
        int64_t sum;
        __riscv_vse64_v_i64m1(&sum, vred, 1);
        y[i] = (long long)sum;
    }
}
