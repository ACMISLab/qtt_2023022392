/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2150
 * Dataset record id: teacher::codenet_4df2d06559dd7595_variant_b::grounded_direct_v1
 * sample_id: codenet_4df2d06559dd7595_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void transform_augmented_blocks(int n, const double A[n][n], const double b[n], double B[n][n + 1]) {
    if (n <= 0) {
        return;
    }

    for (int bi = 0; bi < n; bi += 2) {
        int bi_end = (bi + 2 < n) ? (bi + 2) : n;
        for (int bj = 0; bj < n; bj += 2) {
            int bj_end = (bj + 2 < n) ? (bj + 2) : n;
            double sum = 0.0;
            int count = 0;

            for (int i = bi; i < bi_end; ++i) {
                for (int j = bj; j < bj_end; ++j) {
                    sum += A[i][j];
                    ++count;
                }
            }

            double avg = sum / (double)count;
            for (int i = bi; i < bi_end; ++i) {
                for (int j = bj; j < bj_end; ++j) {
                    double mixed = 0.7 * A[i][j] + 0.3 * avg;
                    if (i == j) {
                        mixed += 0.1 * b[i];
                    }
                    B[i][j] = mixed;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        double local = B[i][i];
        if (i > 0) {
            local += 0.5 * B[i][i - 1];
        }
        if (i + 1 < n) {
            local += 0.5 * B[i][i + 1];
        }
        B[i][n] = b[i] - 0.05 * local;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void transform_augmented_blocks(int n, const double A[n][n], const double b[n], double B[n][n + 1]) {
    if (n <= 0) {
        return;
    }

    for (int bi = 0; bi < n; bi += 2) {
        int bi_end = (bi + 2 < n) ? (bi + 2) : n;
        for (int bj = 0; bj < n; bj += 2) {
            int bj_end = (bj + 2 < n) ? (bj + 2) : n;
            int width = bj_end - bj;
            double sum = 0.0;
            int count = 0;

            for (int i = bi; i < bi_end; ++i) {
                for (int j = bj; j < bj_end; ++j) {
                    sum += A[i][j];
                    ++count;
                }
            }

            double avg = sum / (double)count;
            double avg_term = 0.3 * avg;
            size_t vl = __riscv_vsetvl_e64m1((size_t)width);

            for (int i = bi; i < bi_end; ++i) {
                vfloat64m1_t v = __riscv_vle64_v_f64m1(&A[i][bj], vl);
                vfloat64m1_t vm = __riscv_vfmul_vf_f64m1(v, 0.7, vl);
                vfloat64m1_t vo = __riscv_vfadd_vf_f64m1(vm, avg_term, vl);
                __riscv_vse64_v_f64m1(&B[i][bj], vo, vl);

                if (i >= bj && i < bj_end) {
                    B[i][i] += 0.1 * b[i];
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        double local = B[i][i];
        if (i > 0) {
            local += 0.5 * B[i][i - 1];
        }
        if (i + 1 < n) {
            local += 0.5 * B[i][i + 1];
        }
        B[i][n] = b[i] - 0.05 * local;
    }
}
