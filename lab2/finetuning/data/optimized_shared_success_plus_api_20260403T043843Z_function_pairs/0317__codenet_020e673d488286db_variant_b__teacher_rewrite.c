/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0317
 * Dataset record id: teacher::codenet_020e673d488286db_variant_b::grounded_direct_v1
 * sample_id: codenet_020e673d488286db_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void build_block_augmented_matrix(int n, const double *A, const double *b, double *B) {
    if (n <= 0) {
        return;
    }

    const int stride = n + 1;
    const int tile = 8;

    for (int ii = 0; ii < n; ii += tile) {
        int i_end = ii + tile;
        if (i_end > n) {
            i_end = n;
        }

        for (int jj = 0; jj < n; jj += tile) {
            int j_end = jj + tile;
            if (j_end > n) {
                j_end = n;
            }

            for (int i = ii; i < i_end; ++i) {
                int row = i * n;
                int out_row = i * stride;

                for (int j = jj; j < j_end; ++j) {
                    double center = A[row + j];
                    double sum = center;
                    int count = 1;

                    if (i > 0) {
                        sum += A[(i - 1) * n + j];
                        ++count;
                    }
                    if (i + 1 < n) {
                        sum += A[(i + 1) * n + j];
                        ++count;
                    }
                    if (j > 0) {
                        sum += A[row + (j - 1)];
                        ++count;
                    }
                    if (j + 1 < n) {
                        sum += A[row + (j + 1)];
                        ++count;
                    }

                    double local_avg = sum / (double)count;
                    B[out_row + j] = 0.7 * center + 0.3 * local_avg;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        int out_row = i * stride;
        double row_sum = 0.0;

        for (int j = 0; j < n; ++j) {
            row_sum += B[out_row + j];
        }

        B[out_row + n] = b[i] - row_sum / (double)n;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_block_augmented_matrix(int n, const double *A, const double *b, double *B)
{
    if (n <= 0) {
        return;
    }

    const int stride = n + 1;

    for (int i = 0; i < n; ++i) {
        const int row = i * n;
        const int out_row = i * stride;

        {
            const int j = 0;
            double center = A[row + j];
            double sum = center;
            int count = 1;

            if (i > 0) {
                sum += A[(i - 1) * n + j];
                ++count;
            }
            if (i + 1 < n) {
                sum += A[(i + 1) * n + j];
                ++count;
            }
            if (j > 0) {
                sum += A[row + (j - 1)];
                ++count;
            }
            if (j + 1 < n) {
                sum += A[row + (j + 1)];
                ++count;
            }

            double local_avg = sum / (double)count;
            B[out_row + j] = 0.7 * center + 0.3 * local_avg;
        }

        int j = 1;
        while (j < n - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)((n - 1) - j));

            vfloat64m1_t vcenter = __riscv_vle64_v_f64m1(A + row + j, vl);
            vfloat64m1_t vsum = vcenter;
            int count = 1;

            if (i > 0) {
                vfloat64m1_t vup = __riscv_vle64_v_f64m1(A + (i - 1) * n + j, vl);
                vsum = __riscv_vfadd_vv_f64m1(vsum, vup, vl);
                ++count;
            }
            if (i + 1 < n) {
                vfloat64m1_t vdown = __riscv_vle64_v_f64m1(A + (i + 1) * n + j, vl);
                vsum = __riscv_vfadd_vv_f64m1(vsum, vdown, vl);
                ++count;
            }

            vfloat64m1_t vleft = __riscv_vle64_v_f64m1(A + row + j - 1, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vleft, vl);
            ++count;

            vfloat64m1_t vright = __riscv_vle64_v_f64m1(A + row + j + 1, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vright, vl);
            ++count;

            vfloat64m1_t vavg = __riscv_vfdiv_vf_f64m1(vsum, (double)count, vl);
            vfloat64m1_t vout0 = __riscv_vfmul_vf_f64m1(vcenter, 0.7, vl);
            vfloat64m1_t vout1 = __riscv_vfmul_vf_f64m1(vavg, 0.3, vl);
            vfloat64m1_t vout = __riscv_vfadd_vv_f64m1(vout0, vout1, vl);

            __riscv_vse64_v_f64m1(B + out_row + j, vout, vl);
            j += (int)vl;
        }

        if (n > 1) {
            const int je = n - 1;
            double center = A[row + je];
            double sum = center;
            int count = 1;

            if (i > 0) {
                sum += A[(i - 1) * n + je];
                ++count;
            }
            if (i + 1 < n) {
                sum += A[(i + 1) * n + je];
                ++count;
            }
            if (je > 0) {
                sum += A[row + (je - 1)];
                ++count;
            }
            if (je + 1 < n) {
                sum += A[row + (je + 1)];
                ++count;
            }

            double local_avg = sum / (double)count;
            B[out_row + je] = 0.7 * center + 0.3 * local_avg;
        }
    }

    for (int i = 0; i < n; ++i) {
        int out_row = i * stride;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(B + out_row + j, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
            j += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        double row_sum = __riscv_vfmv_f_s_f64m1_f64(vred);

        B[out_row + n] = b[i] - row_sum / (double)n;
    }
}
