/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3889
 * Dataset record id: teacher::codenet_94c194cb90b1d8b4_variant_b::grounded_direct_v1
 * sample_id: codenet_94c194cb90b1d8b4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void matrix_power3_accumulate(const double input[3][3], unsigned int exp, double output[3][3]) {
    double base[3][3];
    double acc[3][3];
    int i, j, k;

    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            base[i][j] = input[i][j];
            acc[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }

    while (exp) {
        if (exp & 1u) {
            double tmp[3][3];
            for (i = 0; i < 3; ++i) {
                for (j = 0; j < 3; ++j) {
                    double s = 0.0;
                    for (k = 0; k < 3; ++k) {
                        s += acc[i][k] * base[k][j];
                    }
                    tmp[i][j] = s;
                }
            }
            for (i = 0; i < 3; ++i) {
                for (j = 0; j < 3; ++j) {
                    acc[i][j] = tmp[i][j];
                }
            }
        }

        {
            double sq[3][3];
            for (i = 0; i < 3; ++i) {
                for (j = 0; j < 3; ++j) {
                    double s = 0.0;
                    for (k = 0; k < 3; ++k) {
                        s += base[i][k] * base[k][j];
                    }
                    sq[i][j] = s;
                }
            }
            for (i = 0; i < 3; ++i) {
                for (j = 0; j < 3; ++j) {
                    base[i][j] = sq[i][j];
                }
            }
        }

        exp >>= 1u;
    }

    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            output[i][j] = acc[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power3_accumulate(const double input[3][3], unsigned int exp, double output[3][3])
{
    double base[3][3];
    double acc[3][3];
    int i, j, k;
    size_t vl = __riscv_vsetvl_e64m2(3);

    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            base[i][j] = input[i][j];
            acc[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }

    while (exp) {
        if (exp & 1u) {
            double tmp[3][3];
            for (i = 0; i < 3; ++i) {
                vfloat64m2_t row_vec = __riscv_vfmv_v_f_f64m2(0.0, vl);
                for (k = 0; k < 3; ++k) {
                    vfloat64m2_t b_row = __riscv_vle64_v_f64m2((const double *)&base[k][0], vl);
                    row_vec = __riscv_vfmacc_vf_f64m2(row_vec, acc[i][k], b_row, vl);
                }
                __riscv_vse64_v_f64m2((double *)&tmp[i][0], row_vec, vl);
            }
            for (i = 0; i < 3; ++i) {
                vfloat64m2_t t_row = __riscv_vle64_v_f64m2((const double *)&tmp[i][0], vl);
                __riscv_vse64_v_f64m2((double *)&acc[i][0], t_row, vl);
            }
        }

        {
            double sq[3][3];
            for (i = 0; i < 3; ++i) {
                vfloat64m2_t row_vec = __riscv_vfmv_v_f_f64m2(0.0, vl);
                for (k = 0; k < 3; ++k) {
                    vfloat64m2_t b_row = __riscv_vle64_v_f64m2((const double *)&base[k][0], vl);
                    row_vec = __riscv_vfmacc_vf_f64m2(row_vec, base[i][k], b_row, vl);
                }
                __riscv_vse64_v_f64m2((double *)&sq[i][0], row_vec, vl);
            }
            for (i = 0; i < 3; ++i) {
                vfloat64m2_t s_row = __riscv_vle64_v_f64m2((const double *)&sq[i][0], vl);
                __riscv_vse64_v_f64m2((double *)&base[i][0], s_row, vl);
            }
        }

        exp >>= 1u;
    }

    for (i = 0; i < 3; ++i) {
        vfloat64m2_t a_row = __riscv_vle64_v_f64m2((const double *)&acc[i][0], vl);
        __riscv_vse64_v_f64m2((double *)&output[i][0], a_row, vl);
    }
}
