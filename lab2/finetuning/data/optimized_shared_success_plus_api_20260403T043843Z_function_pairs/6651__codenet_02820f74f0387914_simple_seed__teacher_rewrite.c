/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6651
 * Dataset record id: teacher::codenet_02820f74f0387914_simple_seed::grounded_direct_v1
 * sample_id: codenet_02820f74f0387914_simple_seed
 * split: val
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
double mininf(const float *restrict x, const float *restrict y, int n) {
  double res = 0.0;
  for (int i = 0; i < n; ++i) {
    float d = x[i] - y[i];
    float ad = d < 0.0f ? -d : d;
    res = (double)ad > res ? (double)ad : res;
  }
  return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double mininf(const float *restrict x, const float *restrict y, int n)
{
  if (n <= 0) {
    return 0.0;
  }

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
  vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

  for (int i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
    vfloat32m1_t vd = __riscv_vfsub_vv_f32m1(vx, vy, vl);
    vfloat32m1_t vad = __riscv_vfabs_v_f32m1(vd, vl);
    vmax = __riscv_vfmax_vv_f32m1_tu(vmax, vmax, vad, vl);
    i += (int)vl;
  }

  vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
  vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vzero, vlmax);
  float maxf = __riscv_vfmv_f_s_f32m1_f32(vred);
  return (double)maxf;
}
