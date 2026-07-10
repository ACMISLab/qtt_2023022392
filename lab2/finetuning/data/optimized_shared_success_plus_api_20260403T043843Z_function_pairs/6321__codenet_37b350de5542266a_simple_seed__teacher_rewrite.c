/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6321
 * Dataset record id: teacher::codenet_37b350de5542266a_simple_seed::skeleton_first_v1
 * sample_id: codenet_37b350de5542266a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
double rvv_seed_path_sum_complete(const double *restrict coord_xy, int m, int depth)
{
    double sum = 0.0;
    double sqrt(double);

    if (depth == m) {
        for (int i = 1; i < m; ++i) {
            double x1 = coord_xy[2 * (i - 1) + 0];
            double y1 = coord_xy[2 * (i - 1) + 1];
            double x2 = coord_xy[2 * i + 0];
            double y2 = coord_xy[2 * i + 1];
            double dx = x1 - x2;
            double dy = y1 - y2;
            sum += sqrt(dx * dx + dy * dy);
        }
        return sum;
    }

    return 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_path_sum_complete(const double *restrict coord_xy, int m, int depth)
{
    if (depth != m) {
        return 0.0;
    }

    if (m <= 1) {
        return 0.0;
    }

    const int segs = m - 1;
    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i < segs) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(segs - i));

        const double *p1 = coord_xy + (size_t)(2 * i);
        const double *p2 = coord_xy + (size_t)(2 * (i + 1));

        vfloat64m1x2_t a = __riscv_vlseg2e64_v_f64m1x2(p1, vl);
        vfloat64m1x2_t b = __riscv_vlseg2e64_v_f64m1x2(p2, vl);

        vfloat64m1_t x1 = __riscv_vget_v_f64m1x2_f64m1(a, 0);
        vfloat64m1_t y1 = __riscv_vget_v_f64m1x2_f64m1(a, 1);
        vfloat64m1_t x2 = __riscv_vget_v_f64m1x2_f64m1(b, 0);
        vfloat64m1_t y2 = __riscv_vget_v_f64m1x2_f64m1(b, 1);

        vfloat64m1_t dx = __riscv_vfsub_vv_f64m1(x1, x2, vl);
        vfloat64m1_t dy = __riscv_vfsub_vv_f64m1(y1, y2, vl);
        vfloat64m1_t dx2 = __riscv_vfmul_vv_f64m1(dx, dx, vl);
        vfloat64m1_t dy2 = __riscv_vfmul_vv_f64m1(dy, dy, vl);
        vfloat64m1_t sumsq = __riscv_vfadd_vv_f64m1(dx2, dy2, vl);
        vfloat64m1_t dist = __riscv_vfsqrt_v_f64m1(sumsq, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, dist, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vred, 1);
    return sum;
}
