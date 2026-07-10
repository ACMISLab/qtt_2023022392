/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3432
 * Dataset record id: teacher::codenet_823717a2294588fa_variant_b::grounded_direct_v1
 * sample_id: codenet_823717a2294588fa_variant_b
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
double accumulate_block_surface_energy(const double *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0.0;
    }

    double total = 0.0;
    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int base = r * stride + c;
            double vx[4] = {(double)c, (double)(c + 1), (double)(c + 1), (double)c};
            double vy[4] = {(double)r, (double)r, (double)(r + 1), (double)(r + 1)};
            double vz[4] = {
                matrix[base],
                matrix[base + 1],
                matrix[base + stride + 1],
                matrix[base + stride]
            };

            double cx = (double)c + 0.5;
            double cy = (double)r + 0.5;
            double cz = 0.25 * (vz[0] + vz[1] + vz[2] + vz[3]);

            double block_sum = 0.0;
            for (int i = 0; i < 4; ++i) {
                int j = (i + 1) & 3;

                double ax = vx[i] - cx;
                double ay = vy[i] - cy;
                double az = vz[i] - cz;

                double bx = vx[j] - cx;
                double by = vy[j] - cy;
                double bz = vz[j] - cz;

                double nx = ay * bz - az * by;
                double ny = az * bx - ax * bz;
                double nz = ax * by - ay * bx;

                block_sum += nx * nx + ny * ny + nz * nz;
            }

            total += block_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_block_surface_energy(const double *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0.0;
    }

    const int ncols = cols - 1;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)ncols);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const double *row0 = matrix + (ptrdiff_t)r * (ptrdiff_t)stride;
        const double *row1 = row0 + stride;

        for (int c = 0; c < ncols; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(ncols - c));

            vfloat64m1_t z0 = __riscv_vle64_v_f64m1(row0 + c, vl);
            vfloat64m1_t z1 = __riscv_vle64_v_f64m1(row0 + c + 1, vl);
            vfloat64m1_t z3 = __riscv_vle64_v_f64m1(row1 + c, vl);
            vfloat64m1_t z2 = __riscv_vle64_v_f64m1(row1 + c + 1, vl);

            vfloat64m1_t cz = __riscv_vfmul_vf_f64m1(
                __riscv_vfadd_vv_f64m1(__riscv_vfadd_vv_f64m1(z0, z1, vl),
                                      __riscv_vfadd_vv_f64m1(z2, z3, vl), vl),
                0.25, vl);

            vfloat64m1_t az0 = __riscv_vfsub_vv_f64m1(z0, cz, vl);
            vfloat64m1_t az1 = __riscv_vfsub_vv_f64m1(z1, cz, vl);
            vfloat64m1_t az2 = __riscv_vfsub_vv_f64m1(z2, cz, vl);
            vfloat64m1_t az3 = __riscv_vfsub_vv_f64m1(z3, cz, vl);

            vfloat64m1_t vblock =
                __riscv_vfadd_vv_f64m1(
                    __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(az0, az0, vl),
                                          __riscv_vfmul_vv_f64m1(az1, az1, vl), vl),
                    __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(az2, az2, vl),
                                          __riscv_vfmul_vv_f64m1(az3, az3, vl), vl),
                    vl);
            vblock = __riscv_vfadd_vf_f64m1(vblock, 1.0, vl);

            vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vblock, vl);
            c += (int)vl;
        }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax));
}
