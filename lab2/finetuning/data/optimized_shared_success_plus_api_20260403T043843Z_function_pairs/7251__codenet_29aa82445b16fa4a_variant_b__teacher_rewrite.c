/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7251
 * Dataset record id: teacher::codenet_29aa82445b16fa4a_variant_b::grounded_direct_v1
 * sample_id: codenet_29aa82445b16fa4a_variant_b
 * split: test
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
double integrate_grid_trapezoid(const double *grid, int rows, int cols, int stride, double dx, double dy) {
    if (grid == 0 || rows < 2 || cols < 2 || stride < cols || dx <= 0.0 || dy <= 0.0) {
        return 0.0;
    }

    const int block = 8;
    const double cell_area = dx * dy;
    double total = 0.0;

    for (int br = 0; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const double *row0 = grid + r * stride;
                const double *row1 = row0 + stride;

                for (int c = bc; c < c_end; ++c) {
                    double v00 = row0[c];
                    double v01 = row0[c + 1];
                    double v10 = row1[c];
                    double v11 = row1[c + 1];
                    total += 0.25 * (v00 + v01 + v10 + v11) * cell_area;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double integrate_grid_trapezoid(const double *grid, int rows, int cols, int stride, double dx, double dy)
{
    if (grid == 0 || rows < 2 || cols < 2 || stride < cols || dx <= 0.0 || dy <= 0.0) {
        return 0.0;
    }

    const int nrows = rows - 1;
    const int ncols = cols - 1;
    const double lane_scale = 0.25 * dx * dy;

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vacc = vzero;

    for (int r = 0; r < nrows; ++r) {
        const double *row0 = grid + (long)r * stride;
        const double *row1 = row0 + stride;

        for (int c = 0; c < ncols;) {
            size_t vl = __riscv_vsetvl_e64m1((unsigned long)(ncols - c));

            vfloat64m1_t v00 = __riscv_vle64_v_f64m1(row0 + c, vl);
            vfloat64m1_t v01 = __riscv_vle64_v_f64m1(row0 + c + 1, vl);
            vfloat64m1_t v10 = __riscv_vle64_v_f64m1(row1 + c, vl);
            vfloat64m1_t v11 = __riscv_vle64_v_f64m1(row1 + c + 1, vl);

            vfloat64m1_t s0 = __riscv_vfadd_vv_f64m1(v00, v01, vl);
            vfloat64m1_t s1 = __riscv_vfadd_vv_f64m1(v10, v11, vl);
            vfloat64m1_t s = __riscv_vfadd_vv_f64m1(s0, s1, vl);
            vfloat64m1_t contrib = __riscv_vfmul_vf_f64m1(s, lane_scale, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, contrib, vl);

            c += (int)vl;
        }
    }

    (void)__riscv_vsetvl_e64m1((unsigned long)vlmax);
    vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
