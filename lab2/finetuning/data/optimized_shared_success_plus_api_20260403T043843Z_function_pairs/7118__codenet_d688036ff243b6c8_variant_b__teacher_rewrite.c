/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7118
 * Dataset record id: teacher::codenet_d688036ff243b6c8_variant_b::grounded_direct_v1
 * sample_id: codenet_d688036ff243b6c8_variant_b
 * split: val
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
void smooth_matrix_neighbors(int rows, int cols, const double src[rows][cols], double dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double sum = 0.0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr][cc];
                    ++count;
                }
            }

            dst[r][c] = 0.6 * src[r][c] + 0.4 * (sum / (double)count);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_neighbors(int rows, int cols, const double src[rows][cols], double dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                double sum = 0.0;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[rr][cc];
                        ++count;
                    }
                }
                dst[r][c] = 0.6 * src[r][c] + 0.4 * (sum / (double)count);
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }
            double sum = 0.0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr][cc];
                    ++count;
                }
            }
            dst[r][c] = 0.6 * src[r][c] + 0.4 * (sum / (double)count);
        }
    }

    const double w_center = 0.6;
    const double w_sum = 0.4 / 9.0;

    for (int r = 1; r < rows - 1; ++r) {
        const double *top = &src[r - 1][0];
        const double *mid = &src[r][0];
        const double *bot = &src[r + 1][0];
        double *out = &dst[r][0];

        int c = 1;
        while (c < cols - 1) {
            const size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));

            vfloat64m1_t t0 = __riscv_vle64_v_f64m1(top + c - 1, vl);
            vfloat64m1_t t1 = __riscv_vle64_v_f64m1(top + c, vl);
            vfloat64m1_t t2 = __riscv_vle64_v_f64m1(top + c + 1, vl);

            vfloat64m1_t m0 = __riscv_vle64_v_f64m1(mid + c - 1, vl);
            vfloat64m1_t m1 = __riscv_vle64_v_f64m1(mid + c, vl);
            vfloat64m1_t m2 = __riscv_vle64_v_f64m1(mid + c + 1, vl);

            vfloat64m1_t b0 = __riscv_vle64_v_f64m1(bot + c - 1, vl);
            vfloat64m1_t b1 = __riscv_vle64_v_f64m1(bot + c, vl);
            vfloat64m1_t b2 = __riscv_vle64_v_f64m1(bot + c + 1, vl);

            vfloat64m1_t sum = __riscv_vfadd_vv_f64m1(t0, t1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, t2, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, m0, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, m1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, m2, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, b0, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, b1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, b2, vl);

            vfloat64m1_t result = __riscv_vfmul_vf_f64m1(sum, w_sum, vl);
            result = __riscv_vfmacc_vf_f64m1(result, w_center, m1, vl);

            __riscv_vse64_v_f64m1(out + c, result, vl);
            c += (int)vl;
        }
    }
}
