/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1508
 * Dataset record id: teacher::codenet_35e891a2900ef91d_simple_seed::grounded_direct_v1
 * sample_id: codenet_35e891a2900ef91d_simple_seed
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
double factorial(const double *arr, int n){
  double sum = 1.0;
  for (int i = 0; i < n; ++i) {
    sum = arr[i] * sum;
  }
  return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double factorial(const double *arr, int n)
{
  if (n <= 0) return 1.0;

  int i = 0;
  size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
  int vlmax_i = (int)vlmax;
  if (vlmax_i <= 0) {
    double result = 1.0;
    for (i = 0; i < n; ++i) result *= arr[i];
    return result;
  }

  vfloat64m1_t vprod = __riscv_vfmv_v_f_f64m1(1.0, vlmax);
  int full_end = n - (n % vlmax_i);
  for (; i < full_end; i += vlmax_i) {
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(arr + i, vlmax);
    vprod = __riscv_vfmul_vv_f64m1(vprod, vx, vlmax);
  }

  size_t vl = vlmax;
  while (vl > 1) {
    size_t offset = (vl + 1u) >> 1;
    size_t active = vl - offset;

    vfloat64m1_t vshift = __riscv_vslidedown_vx_f64m1(vprod, offset, vl);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
    vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, active, vl);
    vprod = __riscv_vfmul_vv_f64m1_m(m, vprod, vshift, vl);

    vl = offset;
  }

  double result = __riscv_vfmv_f_s_f64m1_f64(vprod);
  for (; i < n; ++i) result *= arr[i];
  return result;
}
