/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3069
 * Dataset record id: teacher::codenet_72ff6fb6798cda93_simple_seed::grounded_direct_v1
 * sample_id: codenet_72ff6fb6798cda93_simple_seed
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
double avg_perm_path_len_fp(const double *x, const double *y, const int *p, int n, int perm_count) {
  if (!x || !y || !p || n <= 1 || perm_count <= 0) return 0.0;
  long long edges = (long long)perm_count * (long long)(n - 1);
  long long t = 0;
  double sum = 0.0;
  while (t < edges) {
    int base = (int)((t / (n - 1)) * n);
    int i = (int)(t % (n - 1)) + 1;
    int a = p[base + i - 1];
    int b = p[base + i];
    double dx = x[a] - x[b];
    double dy = y[a] - y[b];
    sum += __builtin_sqrt(dx * dx + dy * dy);
    t++;
  }
  return sum / (double)perm_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double avg_perm_path_len_fp(const double *x, const double *y, const int *p, int n, int perm_count)
{
  if (!x || !y || !p || n <= 1 || perm_count <= 0) return 0.0;

  const int edges = n - 1;
  const size_t vlmax = __riscv_vsetvl_e64m1((size_t)edges);
  const int vec_edges = edges - (edges % (int)vlmax);

  double sum = 0.0;
  for (int perm = 0; perm < perm_count; perm++) {
    const int *pp = p + (long long)perm * (long long)n;

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    int i = 1;
    for (; i <= vec_edges; i += (int)vlmax) {
      const size_t vl = vlmax;
      vint32mf2_t va_idx = __riscv_vle32_v_i32mf2(pp + i - 1, vl);
      vint32mf2_t vb_idx = __riscv_vle32_v_i32mf2(pp + i, vl);

      vuint32mf2_t va_u32 = __riscv_vreinterpret_v_i32mf2_u32mf2(va_idx);
      vuint32mf2_t vb_u32 = __riscv_vreinterpret_v_i32mf2_u32mf2(vb_idx);

      vuint32mf2_t va_off = __riscv_vsll_vx_u32mf2(va_u32, 3, vl);
      vuint32mf2_t vb_off = __riscv_vsll_vx_u32mf2(vb_u32, 3, vl);

      vfloat64m1_t vxa = __riscv_vluxei32_v_f64m1(x, va_off, vl);
      vfloat64m1_t vya = __riscv_vluxei32_v_f64m1(y, va_off, vl);
      vfloat64m1_t vxb = __riscv_vluxei32_v_f64m1(x, vb_off, vl);
      vfloat64m1_t vyb = __riscv_vluxei32_v_f64m1(y, vb_off, vl);

      vfloat64m1_t vdx = __riscv_vfsub_vv_f64m1(vxa, vxb, vl);
      vfloat64m1_t vdy = __riscv_vfsub_vv_f64m1(vya, vyb, vl);
      vfloat64m1_t vdx2 = __riscv_vfmul_vv_f64m1(vdx, vdx, vl);
      vfloat64m1_t vdy2 = __riscv_vfmul_vv_f64m1(vdy, vdy, vl);
      vfloat64m1_t vsq = __riscv_vfadd_vv_f64m1(vdx2, vdy2, vl);
      vfloat64m1_t vdist = __riscv_vfsqrt_v_f64m1(vsq, vl);

      vacc = __riscv_vfadd_vv_f64m1(vacc, vdist, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double perm_sum = 0.0;
    __riscv_vse64_v_f64m1(&perm_sum, vres, 1);

    for (; i <= edges; i++) {
      int a = pp[i - 1];
      int b = pp[i];
      double dx = x[a] - x[b];
      double dy = y[a] - y[b];
      perm_sum += __builtin_sqrt(dx * dx + dy * dy);
    }

    sum += perm_sum;
  }

  return sum / (double)perm_count;
}
