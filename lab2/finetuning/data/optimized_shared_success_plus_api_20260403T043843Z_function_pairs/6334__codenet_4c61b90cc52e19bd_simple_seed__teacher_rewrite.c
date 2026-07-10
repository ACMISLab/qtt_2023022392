/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6334
 * Dataset record id: teacher::codenet_4c61b90cc52e19bd_simple_seed::skeleton_first_v1
 * sample_id: codenet_4c61b90cc52e19bd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int koch_subdivide_double(const double *x, const double *y, int n, double *ox, double *oy) {
  if (!x || !y || !ox || !oy || n < 2) return 0;
  const double k = 0.86602540378443864676;
  ox[0] = x[0]; oy[0] = y[0];
  int i = 0;
  while (i < n - 1) {
    double ax = x[i], ay = y[i], bx = x[i + 1], by = y[i + 1];
    double dx = (bx - ax) / 3.0, dy = (by - ay) / 3.0;
    double p1x = ax + dx, p1y = ay + dy, p2x = ax + 2.0 * dx, p2y = ay + 2.0 * dy;
    double vx = p2x - p1x, vy = p2y - p1y;
    double px = p1x + 0.5 * vx - k * vy, py = p1y + k * vx + 0.5 * vy;
    int j = 1 + 4 * i;
    ox[j] = p1x; oy[j] = p1y; ox[j + 1] = px; oy[j + 1] = py;
    ox[j + 2] = p2x; oy[j + 2] = p2y; ox[j + 3] = bx; oy[j + 3] = by;
    ++i;
  }
  return 1 + 4 * (n - 1);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int koch_subdivide_double(const double *x, const double *y, int n, double *ox, double *oy)
{
    if (!x || !y || !ox || !oy || n < 2)
        return 0;

    const double k = 0.86602540378443864676;
    ox[0] = x[0];
    oy[0] = y[0];

    const int segs = n - 1;
    const double one_third = 0.3333333333333333333333333333333333;

    int i = 0;
    while (i < segs) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(segs - i));

        vfloat64m1_t vax = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vbx = __riscv_vle64_v_f64m1(x + i + 1, vl);
        vfloat64m1_t vay = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vby = __riscv_vle64_v_f64m1(y + i + 1, vl);

        vfloat64m1_t vdx = __riscv_vfsub_vv_f64m1(vbx, vax, vl);
        vfloat64m1_t vdy = __riscv_vfsub_vv_f64m1(vby, vay, vl);
        vdx = __riscv_vfmul_vf_f64m1(vdx, one_third, vl);
        vdy = __riscv_vfmul_vf_f64m1(vdy, one_third, vl);

        vfloat64m1_t vp1x = __riscv_vfadd_vv_f64m1(vax, vdx, vl);
        vfloat64m1_t vp1y = __riscv_vfadd_vv_f64m1(vay, vdy, vl);

        vfloat64m1_t vdx2 = __riscv_vfmul_vf_f64m1(vdx, 2.0, vl);
        vfloat64m1_t vdy2 = __riscv_vfmul_vf_f64m1(vdy, 2.0, vl);
        vfloat64m1_t vp2x = __riscv_vfadd_vv_f64m1(vax, vdx2, vl);
        vfloat64m1_t vp2y = __riscv_vfadd_vv_f64m1(vay, vdy2, vl);

        vfloat64m1_t vpx = __riscv_vfadd_vv_f64m1(vp1x, __riscv_vfmul_vf_f64m1(vdx, 0.5, vl), vl);
        vpx = __riscv_vfadd_vv_f64m1(vpx, __riscv_vfmul_vf_f64m1(vdy, -k, vl), vl);

        vfloat64m1_t vpy = __riscv_vfadd_vv_f64m1(vp1y, __riscv_vfmul_vf_f64m1(vdx, k, vl), vl);
        vpy = __riscv_vfadd_vv_f64m1(vpy, __riscv_vfmul_vf_f64m1(vdy, 0.5, vl), vl);

        double *oxb = ox + 1 + 4 * i;
        double *oyb = oy + 1 + 4 * i;
        ptrdiff_t stride = (ptrdiff_t)(4 * (ptrdiff_t)sizeof(double));

        __riscv_vsse64_v_f64m1(oxb + 0, stride, vp1x, vl);
        __riscv_vsse64_v_f64m1(oxb + 1, stride, vpx, vl);
        __riscv_vsse64_v_f64m1(oxb + 2, stride, vp2x, vl);
        __riscv_vsse64_v_f64m1(oxb + 3, stride, vbx, vl);

        __riscv_vsse64_v_f64m1(oyb + 0, stride, vp1y, vl);
        __riscv_vsse64_v_f64m1(oyb + 1, stride, vpy, vl);
        __riscv_vsse64_v_f64m1(oyb + 2, stride, vp2y, vl);
        __riscv_vsse64_v_f64m1(oyb + 3, stride, vby, vl);

        i += (int)vl;
    }

    return 1 + 4 * (n - 1);
}
