/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4405
 * Dataset record id: teacher::codenet_aa36404b98a233ed_variant_b::grounded_direct_v1
 * sample_id: codenet_aa36404b98a233ed_variant_b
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
double accumulate_blocked_neighborhood(const double *matrix, double *accum, int rows, int cols, int block_h, int block_w) {
    if (!matrix || !accum || rows < 3 || cols < 3 || block_h <= 0 || block_w <= 0) {
        return 0.0;
    }

    double total = 0.0;

    for (int r0 = 1; r0 < rows - 1; r0 += block_h) {
        int r1 = r0 + block_h;
        if (r1 > rows - 1) {
            r1 = rows - 1;
        }

        for (int c0 = 1; c0 < cols - 1; c0 += block_w) {
            int c1 = c0 + block_w;
            if (c1 > cols - 1) {
                c1 = cols - 1;
            }

            for (int r = r0; r < r1; ++r) {
                const double *up = matrix + (r - 1) * cols;
                const double *mid = matrix + r * cols;
                const double *down = matrix + (r + 1) * cols;
                double *out_row = accum + r * cols;

                for (int c = c0; c < c1; ++c) {
                    double v = up[c - 1] + up[c] + up[c + 1]
                             + mid[c - 1] + mid[c] + mid[c + 1]
                             + down[c - 1] + down[c] + down[c + 1];
                    out_row[c] = v;
                    total += v;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_blocked_neighborhood(const double *matrix, double *accum, int rows, int cols, int block_h, int block_w)
{
    if (!matrix || !accum || rows < 3 || cols < 3 || block_h <= 0 || block_w <= 0) {
        return 0.0;
    }

    double total = 0.0;

    for (int r0 = 1; r0 < rows - 1; r0 += block_h) {
        int r1 = r0 + block_h;
        if (r1 > rows - 1) {
            r1 = rows - 1;
        }

        for (int c0 = 1; c0 < cols - 1; c0 += block_w) {
            int c1 = c0 + block_w;
            if (c1 > cols - 1) {
                c1 = cols - 1;
            }

            for (int r = r0; r < r1; ++r) {
                const double *up = matrix + (r - 1) * cols;
                const double *mid = matrix + r * cols;
                const double *down = matrix + (r + 1) * cols;
                double *out_row = accum + r * cols;

                int span = c1 - c0;
                size_t vlmax = __riscv_vsetvl_e64m1((size_t)span);
                vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
                vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

                int c = c0;
                for (; c + (int)vlmax <= c1; c += (int)vlmax) {
                    vfloat64m1_t v = __riscv_vle64_v_f64m1(up + (c - 1), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(up + c, vlmax), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(up + (c + 1), vlmax), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(mid + (c - 1), vlmax), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(mid + c, vlmax), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(mid + (c + 1), vlmax), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(down + (c - 1), vlmax), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(down + c, vlmax), vlmax);
                    v = __riscv_vfadd_vv_f64m1(v, __riscv_vle64_v_f64m1(down + (c + 1), vlmax), vlmax);

                    __riscv_vse64_v_f64m1(out_row + c, v, vlmax);
                    vacc = __riscv_vfadd_vv_f64m1(vacc, v, vlmax);
                }

                vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
                double tmp = 0.0;
                __riscv_vse64_v_f64m1(&tmp, vred, 1);
                total += tmp;

                for (; c < c1; ++c) {
                    double v = up[c - 1] + up[c] + up[c + 1] + mid[c - 1] + mid[c] + mid[c + 1] + down[c - 1] +
                               down[c] + down[c + 1];
                    out_row[c] = v;
                    total += v;
                }
            }
        }
    }

    return total;
}
