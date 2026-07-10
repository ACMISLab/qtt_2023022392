/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3863
 * Dataset record id: teacher::codenet_93d8004542aa274a_simple_seed::grounded_direct_v1
 * sample_id: codenet_93d8004542aa274a_simple_seed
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
int rvv_simple_seed_fp(const float *a, const float *b, int n, float f, float *out, float *max_passed) {
  float maxv = -3.402823466e+38f;
  int count = 0;
  for (int i = 0; i < n; ++i) {
    float ai = a[i];
    float bi = b[i];
    float val = 100.0f * ai * ai + 100.0f * bi * bi;
    out[i] = val;
    int pass = (val <= f);
    count += pass;
    float masked = pass ? val : -3.402823466e+38f;
    maxv = (masked > maxv) ? masked : maxv;
  }
  *max_passed = maxv;
  return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_simple_seed_fp(const float *a, const float *b, int n, float f, float *out, float *max_passed) {
  const float minf = -3.402823466e+38f;
  if (n <= 0) {
    *max_passed = minf;
    return 0;
  }

  uintptr_t as = (uintptr_t)a;
  uintptr_t bs = (uintptr_t)b;
  uintptr_t os = (uintptr_t)out;
  uintptr_t bytes = (uintptr_t)n * (uintptr_t)sizeof(float);
  int need_scalar = 0;
  if (os > as && os < as + bytes) need_scalar = 1;
  if (os > bs && os < bs + bytes) need_scalar = 1;

  if (need_scalar) {
    float maxv = minf;
    int count = 0;
    for (int i = 0; i < n; ++i) {
      float ai = a[i];
      float bi = b[i];
      float val = 100.0f * ai * ai + 100.0f * bi * bi;
      out[i] = val;
      int pass = (val <= f);
      count += pass;
      float masked = pass ? val : minf;
      maxv = (masked > maxv) ? masked : maxv;
    }
    *max_passed = maxv;
    return count;
  }

  const size_t un = (size_t)n;
  const size_t vl = __riscv_vsetvl_e32m1(un);

  vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
  vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(minf, vl);

  size_t i = 0;
  for (; i + vl <= un; i += vl) {
    vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
    vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
    vfloat32m1_t va2 = __riscv_vfmul_vv_f32m1(va, va, vl);
    vfloat32m1_t vb2 = __riscv_vfmul_vv_f32m1(vb, vb, vl);
    vfloat32m1_t vout =
        __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(va2, vb2, vl), 100.0f, vl);
    __riscv_vse32_v_f32m1(out + i, vout, vl);

    vbool32_t vpass = __riscv_vmfle_vf_f32m1_b32(vout, f, vl);
    vcount = __riscv_vadd_vx_i32m1_m(vpass, vcount, 1, vl);
    vmax = __riscv_vfmax_vv_f32m1_m(vpass, vmax, vout, vl);
  }

  const size_t remaining = un - i;
  if (remaining) {
    const size_t vl_tail = __riscv_vsetvl_e32m1(remaining);
    vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl_tail);
    vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl_tail);
    vfloat32m1_t va2 = __riscv_vfmul_vv_f32m1(va, va, vl_tail);
    vfloat32m1_t vb2 = __riscv_vfmul_vv_f32m1(vb, vb, vl_tail);
    vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(
        __riscv_vfadd_vv_f32m1(va2, vb2, vl_tail), 100.0f, vl_tail);
    __riscv_vse32_v_f32m1(out + i, vout, vl_tail);

    vbool32_t vpass = __riscv_vmfle_vf_f32m1_b32(vout, f, vl_tail);
    vcount = __riscv_vadd_vx_i32m1_m(vpass, vcount, 1, vl_tail);
    vmax = __riscv_vfmax_vv_f32m1_m(vpass, vmax, vout, vl_tail);
  }

  vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, vl), vl);
  int32_t count32 = 0;
  __riscv_vse32_v_i32m1(&count32, vsum, 1);

  vfloat32m1_t vredmax =
      __riscv_vfredmax_vs_f32m1_f32m1(vmax, __riscv_vfmv_v_f_f32m1(minf, vl), vl);
  __riscv_vse32_v_f32m1(max_passed, vredmax, 1);

  return (int)count32;
}
