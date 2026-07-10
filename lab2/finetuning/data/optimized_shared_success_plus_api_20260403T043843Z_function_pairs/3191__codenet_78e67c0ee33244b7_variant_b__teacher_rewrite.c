/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3191
 * Dataset record id: teacher::codenet_78e67c0ee33244b7_variant_b::grounded_direct_v1
 * sample_id: codenet_78e67c0ee33244b7_variant_b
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
double accumulate_block_cross_area(const double *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0.0;
    }

    double total = 0.0;

    for (int br = 0; br < rows - 1; br += 4) {
        int r_end = br + 4;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const double *row0 = matrix + r * stride;
                const double *row1 = row0 + stride;

                for (int c = bc; c < c_end; ++c) {
                    double a = row0[c];
                    double b = row0[c + 1];
                    double d = row1[c];
                    double e = row1[c + 1];
                    total += a * e - b * d;
                }
            }
        }
    }

    if (total < 0.0) {
        total = -total;
    }

    return 0.5 * total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_block_cross_area(const double *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0.0;
    }

    const int width = cols - 1;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)width);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    double tail = 0.0;

    for (int r = 0; r < rows - 1; ++r) {
        const double *row0 = matrix + r * stride;
        const double *row1 = row0 + stride;

        int c = 0;
        while (c + (int)vlmax <= width) {
            vfloat64m1_t va = __riscv_vle64_v_f64m1(row0 + c, vlmax);
            vfloat64m1_t vb = __riscv_vle64_v_f64m1(row0 + c + 1, vlmax);
            vfloat64m1_t vd = __riscv_vle64_v_f64m1(row1 + c, vlmax);
            vfloat64m1_t ve = __riscv_vle64_v_f64m1(row1 + c + 1, vlmax);

            vfloat64m1_t vae = __riscv_vfmul_vv_f64m1(va, ve, vlmax);
            vfloat64m1_t vbd = __riscv_vfmul_vv_f64m1(vb, vd, vlmax);
            vfloat64m1_t vdet = __riscv_vfsub_vv_f64m1(vae, vbd, vlmax);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vdet, vlmax);

            c += (int)vlmax;
        }

        for (; c < width; ++c) {
            tail += row0[c] * row1[c + 1] - row0[c + 1] * row1[c];
        }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double total = __riscv_vfmv_f_s_f64m1_f64(vres) + tail;

    if (total < 0.0) {
        total = -total;
    }

    return 0.5 * total;
}
