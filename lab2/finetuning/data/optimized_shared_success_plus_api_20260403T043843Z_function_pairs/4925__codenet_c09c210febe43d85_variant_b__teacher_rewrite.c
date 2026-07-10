/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4925
 * Dataset record id: teacher::codenet_c09c210febe43d85_variant_b::grounded_direct_v1
 * sample_id: codenet_c09c210febe43d85_variant_b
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
void generate_and_smooth_matrix(double *matrix, double *smoothed, int rows, int cols, int stride, double a, double b, unsigned int *state) {
    if (matrix == 0 || smoothed == 0 || state == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    unsigned int s = *state;
    if (s == 0u) {
        s = 2463534242u;
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;
        for (int j = 0; j < cols; ++j) {
            s = s * 1664525u + 1013904223u;
            double u = (double)(s & 0x00FFFFFFu) / 16777215.0;
            matrix[base + j] = a + (b - a) * u;
        }
    }

    for (int i = 0; i < rows; ++i) {
        int out_base = i * stride;
        for (int j = 0; j < cols; ++j) {
            double sum = 0.0;
            int count = 0;

            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= rows) {
                    continue;
                }

                int in_base = r * stride;
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    sum += matrix[in_base + c];
                    ++count;
                }
            }

            smoothed[out_base + j] = sum / (double)count;
        }
    }

    *state = s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void generate_and_smooth_matrix(double *matrix, double *smoothed, int rows, int cols, int stride, double a, double b, unsigned int *state)
{
    if (matrix == 0 || smoothed == 0 || state == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    unsigned int s = *state;
    if (s == 0u) {
        s = 2463534242u;
    }
    double range = b - a;

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;
        for (int j = 0; j < cols; ++j) {
            s = s * 1664525u + 1013904223u;
            double u = (double)(s & 0x00FFFFFFu) / 16777215.0;
            matrix[base + j] = a + range * u;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            int out_base = i * stride;
            for (int j = 0; j < cols; ++j) {
                double sum = 0.0;
                int count = 0;
                for (int di = -1; di <= 1; ++di) {
                    int r = i + di;
                    if (r < 0 || r >= rows) {
                        continue;
                    }
                    int in_base = r * stride;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int c = j + dj;
                        if (c < 0 || c >= cols) {
                            continue;
                        }
                        sum += matrix[in_base + c];
                        ++count;
                    }
                }
                smoothed[out_base + j] = sum / (double)count;
            }
        }
        *state = s;
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int out_base = i * stride;

        if (i == 0 || i == rows - 1) {
            for (int j = 0; j < cols; ++j) {
                double sum = 0.0;
                int count = 0;
                for (int di = -1; di <= 1; ++di) {
                    int r = i + di;
                    if (r < 0 || r >= rows) {
                        continue;
                    }
                    int in_base = r * stride;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int c = j + dj;
                        if (c < 0 || c >= cols) {
                            continue;
                        }
                        sum += matrix[in_base + c];
                        ++count;
                    }
                }
                smoothed[out_base + j] = sum / (double)count;
            }
            continue;
        }

        for (int edge = 0; edge < 2; ++edge) {
            int j = (edge == 0) ? 0 : (cols - 1);
            double sum = 0.0;
            int count = 0;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= rows) {
                    continue;
                }
                int in_base = r * stride;
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    sum += matrix[in_base + c];
                    ++count;
                }
            }
            smoothed[out_base + j] = sum / (double)count;
        }

        const double *row_above = matrix + (i - 1) * stride;
        const double *row_curr = matrix + i * stride;
        const double *row_below = matrix + (i + 1) * stride;
        double *out_row = smoothed + out_base;
        const double inv9 = 1.0 / 9.0;

        int j = 1;
        int limit = cols - 1;
        while (j < limit) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - j));

            vfloat64m1_t a0 = __riscv_vle64_v_f64m1(row_above + (j - 1), vl);
            vfloat64m1_t a1 = __riscv_vle64_v_f64m1(row_above + j, vl);
            vfloat64m1_t a2 = __riscv_vle64_v_f64m1(row_above + (j + 1), vl);

            vfloat64m1_t b0 = __riscv_vle64_v_f64m1(row_curr + (j - 1), vl);
            vfloat64m1_t b1 = __riscv_vle64_v_f64m1(row_curr + j, vl);
            vfloat64m1_t b2 = __riscv_vle64_v_f64m1(row_curr + (j + 1), vl);

            vfloat64m1_t c0 = __riscv_vle64_v_f64m1(row_below + (j - 1), vl);
            vfloat64m1_t c1 = __riscv_vle64_v_f64m1(row_below + j, vl);
            vfloat64m1_t c2 = __riscv_vle64_v_f64m1(row_below + (j + 1), vl);

            vfloat64m1_t sum = __riscv_vfadd_vv_f64m1(a0, a1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, a2, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, b0, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, b1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, b2, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, c0, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, c1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, c2, vl);

            vfloat64m1_t avg = __riscv_vfmul_vf_f64m1(sum, inv9, vl);
            __riscv_vse64_v_f64m1(out_row + j, avg, vl);

            j += (int)vl;
        }
    }

    *state = s;
}
