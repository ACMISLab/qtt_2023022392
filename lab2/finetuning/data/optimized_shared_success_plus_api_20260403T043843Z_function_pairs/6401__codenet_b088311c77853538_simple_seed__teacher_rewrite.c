/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6401
 * Dataset record id: teacher::codenet_b088311c77853538_simple_seed::skeleton_first_v1
 * sample_id: codenet_b088311c77853538_simple_seed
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
void rvv_seed_newton_sqrt256_f64(const double *restrict in, double *restrict out, int n) {
  for (int i = 0; i < n; ++i) {
    long double a = (long double)in[i];
    long double b = 3.0L;
    for (int it = 0; it < 256; ++it) {
      b = (b * 0.5L) + (a / (2.0L * b));
    }
    out[i] = (double)b;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_newton_sqrt256_f64(const double *restrict in, double *restrict out, int n)
{
  for (int i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));
    vfloat64m2_t va = __riscv_vle64_v_f64m2(in + i, vl);
    vfloat64m2_t vb = __riscv_vfmv_v_f_f64m2(3.0, vl);

    for (int it = 0; it < 256; ++it) {
      vfloat64m2_t vq = __riscv_vfdiv_vv_f64m2(va, vb, vl);
      vfloat64m2_t vsum = __riscv_vfadd_vv_f64m2(vb, vq, vl);
      vb = __riscv_vfmul_vf_f64m2(vsum, 0.5, vl);
    }

    __riscv_vse64_v_f64m2(out + i, vb, vl);
    i += (int)vl;
  }
}
