/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2264
 * Dataset record id: teacher::codenet_51ef3fcfd0ca1f14_variant_b::grounded_direct_v1
 * sample_id: codenet_51ef3fcfd0ca1f14_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
void apply_matrix_power_to_vector(const double *mat, const double *x, double *y, int n, unsigned int power)
{
    double base[n][n];
    double squared[n][n];
    double vec[n];
    double next_vec[n];
    int i, j, k;

    for (i = 0; i < n; ++i) {
        vec[i] = x[i];
        for (j = 0; j < n; ++j) {
            base[i][j] = mat[i * n + j];
        }
    }

    while (power > 0) {
        if (power & 1u) {
            for (i = 0; i < n; ++i) {
                double sum = 0.0;
                for (j = 0; j < n; ++j) {
                    sum += base[i][j] * vec[j];
                }
                next_vec[i] = sum;
            }
            for (i = 0; i < n; ++i) {
                vec[i] = next_vec[i];
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                double sum = 0.0;
                for (k = 0; k < n; ++k) {
                    sum += base[i][k] * base[k][j];
                }
                squared[i][j] = sum;
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) {
                base[i][j] = squared[i][j];
            }
        }

        power >>= 1;
    }

    for (i = 0; i < n; ++i) {
        y[i] = vec[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_matrix_power_to_vector(const double *mat, const double *x, double *y, int n, unsigned int power)
{
    double base[n][n];
    double squared[n][n];
    double vec[n];
    double next_vec[n];
    int i, j, k;

    for (i = 0; i < n; ++i) {
        vec[i] = x[i];
        for (j = 0; j < n; ++j) {
            base[i][j] = mat[j * n + i];
        }
    }

    while (power > 0) {
        if (power & 1u) {
            i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);
                for (j = 0; j < n; ++j) {
                    vfloat64m1_t vcol = __riscv_vle64_v_f64m1(&base[j][i], vl);
                    vacc = __riscv_vfmacc_vf_f64m1(vacc, vec[j], vcol, vl);
                }
                __riscv_vse64_v_f64m1(&next_vec[i], vacc, vl);
                i += (int)vl;
            }

            i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                vfloat64m1_t vsrc = __riscv_vle64_v_f64m1(&next_vec[i], vl);
                __riscv_vse64_v_f64m1(&vec[i], vsrc, vl);
                i += (int)vl;
            }
        }

        for (i = 0; i < n; ++i) {
            j = 0;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);
                for (k = 0; k < n; ++k) {
                    vfloat64m1_t vbk = __riscv_vle64_v_f64m1(&base[k][j], vl);
                    vacc = __riscv_vfmacc_vf_f64m1(vacc, base[i][k], vbk, vl);
                }
                __riscv_vse64_v_f64m1(&squared[i][j], vacc, vl);
                j += (int)vl;
            }
        }

        for (i = 0; i < n; ++i) {
            j = 0;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t vsrc = __riscv_vle64_v_f64m1(&squared[i][j], vl);
                __riscv_vse64_v_f64m1(&base[i][j], vsrc, vl);
                j += (int)vl;
            }
        }

        power >>= 1;
    }

    for (i = 0; i < n; ++i) {
        y[i] = vec[i];
    }
}
