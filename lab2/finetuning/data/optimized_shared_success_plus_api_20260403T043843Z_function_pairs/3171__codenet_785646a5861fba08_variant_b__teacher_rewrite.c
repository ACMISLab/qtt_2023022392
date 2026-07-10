/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3171
 * Dataset record id: teacher::codenet_785646a5861fba08_variant_b::grounded_direct_v1
 * sample_id: codenet_785646a5861fba08_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
double seeded_block_fill_and_det(double *mat, int n, unsigned int seed, double low, double high) {
    int bi, bj, i, j, k;
    unsigned int state = seed;
    double span;
    double det = 1.0;
    int sign = 1;

    if (mat == 0 || n <= 0) {
        return 0.0;
    }

    span = high - low;

    for (bi = 0; bi < n; bi += 2) {
        int i_end = bi + 2;
        if (i_end > n) {
            i_end = n;
        }
        for (bj = 0; bj < n; bj += 2) {
            int j_end = bj + 2;
            if (j_end > n) {
                j_end = n;
            }
            for (i = bi; i < i_end; ++i) {
                for (j = bj; j < j_end; ++j) {
                    state = state * 1664525u + 1013904223u;
                    mat[i * n + j] = low + span * ((double)state / 4294967295.0);
                    if (i == j) {
                        mat[i * n + j] += 1e-6;
                    }
                }
            }
        }
    }

    for (k = 0; k < n; ++k) {
        int pivot = k;
        double max_abs = mat[k * n + k];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (i = k + 1; i < n; ++i) {
            double v = mat[i * n + k];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = i;
            }
        }

        if (max_abs < 1e-12) {
            return 0.0;
        }

        if (pivot != k) {
            for (j = k; j < n; ++j) {
                double tmp = mat[k * n + j];
                mat[k * n + j] = mat[pivot * n + j];
                mat[pivot * n + j] = tmp;
            }
            sign = -sign;
        }

        {
            double pivot_val = mat[k * n + k];
            det *= pivot_val;

            for (i = k + 1; i < n; ++i) {
                double factor = mat[i * n + k] / pivot_val;
                mat[i * n + k] = 0.0;
                for (j = k + 1; j < n; ++j) {
                    mat[i * n + j] -= factor * mat[k * n + j];
                }
            }
        }
    }

    return sign < 0 ? -det : det;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seeded_block_fill_and_det(double *mat, int n, unsigned int seed, double low, double high)
{
    int bi, bj, i, j, k;
    unsigned int state = seed;
    double span;
    double det = 1.0;
    int sign = 1;

    if (mat == 0 || n <= 0) {
        return 0.0;
    }

    span = high - low;

    for (bi = 0; bi < n; bi += 2) {
        int i_end = bi + 2;
        if (i_end > n) {
            i_end = n;
        }
        for (bj = 0; bj < n; bj += 2) {
            int j_end = bj + 2;
            if (j_end > n) {
                j_end = n;
            }
            for (i = bi; i < i_end; ++i) {
                for (j = bj; j < j_end; ++j) {
                    state = state * 1664525u + 1013904223u;
                    mat[i * n + j] = low + span * ((double)state / 4294967295.0);
                    if (i == j) {
                        mat[i * n + j] += 1e-6;
                    }
                }
            }
        }
    }

    for (k = 0; k < n; ++k) {
        int pivot = k;
        double max_abs = mat[k * n + k];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (i = k + 1; i < n; ++i) {
            double v = mat[i * n + k];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = i;
            }
        }

        if (max_abs < 1e-12) {
            return 0.0;
        }

        if (pivot != k) {
            for (j = k; j < n; ++j) {
                double tmp = mat[k * n + j];
                mat[k * n + j] = mat[pivot * n + j];
                mat[pivot * n + j] = tmp;
            }
            sign = -sign;
        }

        {
            double pivot_val = mat[k * n + k];
            det *= pivot_val;

            for (i = k + 1; i < n; ++i) {
                double factor = mat[i * n + k] / pivot_val;
                double *rowk = mat + k * n;
                double *rowi = mat + i * n;
                mat[i * n + k] = 0.0;

                for (j = k + 1; j < n; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                    vfloat64m1_t vk = __riscv_vle64_v_f64m1(rowk + j, vl);
                    vfloat64m1_t vi = __riscv_vle64_v_f64m1(rowi + j, vl);
                    vfloat64m1_t vout = __riscv_vfsub_vv_f64m1(vi, __riscv_vfmul_vf_f64m1(vk, factor, vl), vl);
                    __riscv_vse64_v_f64m1(rowi + j, vout, vl);

                    j += (int)vl;
                }
            }
        }
    }

    return sign < 0 ? -det : det;
}
