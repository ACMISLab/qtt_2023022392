/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0605
 * Dataset record id: teacher::codenet_17caff5a527b96a5_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_17caff5a527b96a5_variant_b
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
double integrate_blocked_field_energy(const double *field, int rows, int cols, int stride,
                                      int tile_h, int tile_w, double dx, double dy) {
    if (!field || rows < 2 || cols < 2 || stride < cols || dx <= 0.0 || dy <= 0.0) {
        return 0.0;
    }

    if (tile_h < 1) tile_h = 1;
    if (tile_w < 1) tile_w = 1;

    double total = 0.0;

    for (int br = 0; br < rows - 1; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 0; bc < cols - 1; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                const double *row0 = field + r * stride;
                const double *row1 = row0 + stride;

                for (int c = bc; c < c_end; ++c) {
                    double a = row0[c];
                    double b = row0[c + 1];
                    double d = row1[c];
                    double e = row1[c + 1];

                    double cell_avg = 0.25 * (a + b + d + e);
                    double gx = 0.5 * ((b - a) + (e - d)) / dx;
                    double gy = 0.5 * ((d - a) + (e - b)) / dy;

                    total += (cell_avg * cell_avg + gx * gx + gy * gy) * dx * dy;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double integrate_blocked_field_energy(const double *field, int rows, int cols, int stride, int tile_h, int tile_w, double dx, double dy)
{
    if (!field || rows < 2 || cols < 2 || stride < cols || dx <= 0.0 || dy <= 0.0) {
        return 0.0;
    }

    if (tile_h < 1) tile_h = 1;
    if (tile_w < 1) tile_w = 1;

    const double quarter = 0.25;
    const double inv_dx = 0.5 / dx;
    const double inv_dy = 0.5 / dy;
    const double area = dx * dy;

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int br = 0; br < rows - 1; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 0; bc < cols - 1; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                const double *row0 = field + (ptrdiff_t)r * (ptrdiff_t)stride;
                const double *row1 = row0 + stride;

                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(c_end - c));
                    vfloat64m1_t va = __riscv_vle64_v_f64m1(row0 + c, vl);
                    vfloat64m1_t vb = __riscv_vle64_v_f64m1(row0 + c + 1, vl);
                    vfloat64m1_t vd = __riscv_vle64_v_f64m1(row1 + c, vl);
                    vfloat64m1_t ve = __riscv_vle64_v_f64m1(row1 + c + 1, vl);

                    vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(va, vb, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, vd, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, ve, vl);
                    vfloat64m1_t vavg = __riscv_vfmul_vf_f64m1(vsum, quarter, vl);

                    vfloat64m1_t vgx_num =
                        __riscv_vfadd_vv_f64m1(__riscv_vfsub_vv_f64m1(vb, va, vl),
                                               __riscv_vfsub_vv_f64m1(ve, vd, vl), vl);
                    vfloat64m1_t vgx = __riscv_vfmul_vf_f64m1(vgx_num, inv_dx, vl);

                    vfloat64m1_t vgy_num =
                        __riscv_vfadd_vv_f64m1(__riscv_vfsub_vv_f64m1(vd, va, vl),
                                               __riscv_vfsub_vv_f64m1(ve, vb, vl), vl);
                    vfloat64m1_t vgy = __riscv_vfmul_vf_f64m1(vgy_num, inv_dy, vl);

                    vfloat64m1_t venergy = __riscv_vfmul_vv_f64m1(vavg, vavg, vl);
                    venergy = __riscv_vfmacc_vv_f64m1(venergy, vgx, vgx, vl);
                    venergy = __riscv_vfmacc_vv_f64m1(venergy, vgy, vgy, vl);
                    venergy = __riscv_vfmul_vf_f64m1(venergy, area, vl);
                    vacc = __riscv_vfadd_vv_f64m1(vacc, venergy, vl);

                    c += (int)vl;
                }
            }
        }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
