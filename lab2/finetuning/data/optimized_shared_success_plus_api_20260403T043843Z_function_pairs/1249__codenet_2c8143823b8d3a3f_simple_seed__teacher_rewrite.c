/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1249
 * Dataset record id: teacher::codenet_2c8143823b8d3a3f_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c8143823b8d3a3f_simple_seed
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
double simple_seed_max_pair_distance(const double *restrict x, const double *restrict y, int n)
{
  extern double sqrt(double);

  double v_max = 0.0;

  for (int i = 0; i < n; ++i)
  {
    const double xi = x[i];
    const double yi = y[i];

    for (int j = 0; j < n; ++j)
    {
      const double dx = xi - x[j];
      const double dy = yi - y[j];
      const double d2 = dx * dx + dy * dy;
      const double vmax2 = v_max * v_max;

      v_max = (d2 > vmax2) ? sqrt(d2) : v_max;
    }
  }

  return v_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_max_pair_distance(const double *restrict x, const double *restrict y, int n)
{
double sqrt(double);

  if (n <= 0)
    return 0.0;

  unsigned long vlmax = __riscv_vsetvl_e64m1((unsigned long)-1);
  vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

  for (int i = 0; i < n; ++i)
  {
    const double xi = x[i];
    const double yi = y[i];

    for (int j = 0; j < n; )
    {
      unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)(n - j));

      vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + j, vl);
      vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + j, vl);

      vfloat64m1_t dx = __riscv_vfsub_vf_f64m1(vx, xi, vl);
      vfloat64m1_t dy = __riscv_vfsub_vf_f64m1(vy, yi, vl);

      vfloat64m1_t dx2 = __riscv_vfmul_vv_f64m1(dx, dx, vl);
      vfloat64m1_t dy2 = __riscv_vfmul_vv_f64m1(dy, dy, vl);
      vfloat64m1_t d2v = __riscv_vfadd_vv_f64m1(dx2, dy2, vl);

      vmax = __riscv_vfmax_vv_f64m1(vmax, d2v, vl);

      j += (int)vl;
    }
  }

  __riscv_vsetvl_e64m1(vlmax);
  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vzero, vlmax);
  double max_d2 = __riscv_vfmv_f_s_f64m1_f64(vred);

  return sqrt(max_d2);
}
