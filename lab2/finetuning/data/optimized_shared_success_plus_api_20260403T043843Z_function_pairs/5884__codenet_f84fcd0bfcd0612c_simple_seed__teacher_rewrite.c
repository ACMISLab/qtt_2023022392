/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5884
 * Dataset record id: teacher::codenet_f84fcd0bfcd0612c_simple_seed::grounded_direct_v1
 * sample_id: codenet_f84fcd0bfcd0612c_simple_seed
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
void rvv_seed_pow_squaring_f64(const double *restrict in, double *restrict out, int n, int key) {
  int i = 0;
  while (i < n) {
    double a = in[i];
    double r = 1.0;
    int x = key;
    while (x > 0) {
      r *= (x & 1) ? a : 1.0;
      x >>= 1;
      a *= a;
    }
    out[i] = r;
    ++i;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_pow_squaring_f64(const double *restrict in, double *restrict out, int n, int key)
{
  int i = 0;

  if (key <= 0) {
    while (i < n) {
      size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
      vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
      __riscv_vse64_v_f64m1(out + i, vone, vl);
      i += (int)vl;
    }
    return;
  }

  if (key == 1) {
    while (i < n) {
      size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
      vfloat64m1_t va = __riscv_vle64_v_f64m1(in + i, vl);
      __riscv_vse64_v_f64m1(out + i, va, vl);
      i += (int)vl;
    }
    return;
  }

  while (i < n) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
    vfloat64m1_t va = __riscv_vle64_v_f64m1(in + i, vl);
    vfloat64m1_t vr = __riscv_vfmv_v_f_f64m1(1.0, vl);

    int x = key;
    while (x > 0) {
      if (x & 1) {
        vr = __riscv_vfmul_vv_f64m1(vr, va, vl);
      }
      va = __riscv_vfmul_vv_f64m1(va, va, vl);
      x >>= 1;
    }

    __riscv_vse64_v_f64m1(out + i, vr, vl);
    i += (int)vl;
  }
}
