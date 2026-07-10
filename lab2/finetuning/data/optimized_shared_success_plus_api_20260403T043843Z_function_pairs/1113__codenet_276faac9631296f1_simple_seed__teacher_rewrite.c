/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1113
 * Dataset record id: teacher::codenet_276faac9631296f1_simple_seed::grounded_direct_v1
 * sample_id: codenet_276faac9631296f1_simple_seed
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
double rvv_seed_memoized_product_eq_nk_fp(int n, int k, const double *restrict a,
                                         double *restrict mem,
                                         unsigned char *restrict mem_valid,
                                         int ld) {
  if (ld <= 0 || n < 0 || k < 0 || k >= ld) return 0.0;

  int idx = n * ld + k;
  if (mem_valid[idx]) return mem[idx];

  if (n == k) {
    double ret = 1.0;
    for (int i = 1; i <= n; ++i) {
      ret *= a[i];
    }
    mem[idx] = ret;
    mem_valid[idx] = 1;
    return ret;
  }

  return 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_memoized_product_eq_nk_fp(int n, int k, const double *restrict a, double *restrict mem, unsigned char *restrict mem_valid, int ld)
{
  if (ld <= 0 || n < 0 || k < 0 || k >= ld) return 0.0;

  int idx = n * ld + k;
  if (mem_valid[idx]) return mem[idx];

  if (n == k) {
    if (n == 0) {
      mem[idx] = 1.0;
      mem_valid[idx] = 1;
      return 1.0;
    }

    size_t vl = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vprod = __riscv_vfmv_v_f_f64m1(1.0, vl);

    size_t n_sz = (size_t)n;
    size_t i = 1;
    for (; i + vl - 1 <= n_sz; i += vl) {
      vfloat64m1_t v = __riscv_vle64_v_f64m1(a + i, vl);
      vprod = __riscv_vfmul_vv_f64m1(vprod, v, vl);
    }

    double tail = 1.0;
    for (; i <= n_sz; ++i) tail *= a[i];

    vfloat64m1_t cur = vprod;
    size_t cur_vl = vl;
    double odd_prod = 1.0;
    while (cur_vl > 1) {
      if (cur_vl & 1) {
        vfloat64m1_t last_v = __riscv_vslidedown_vx_f64m1(cur, cur_vl - 1, 1);
        odd_prod *= __riscv_vfmv_f_s_f64m1_f64(last_v);
      }

      size_t half = cur_vl >> 1;
      vfloat64m1_t shifted = __riscv_vslidedown_vx_f64m1(cur, 1, half);
      cur = __riscv_vfmul_vv_f64m1(cur, shifted, half);
      cur_vl = half;
    }

    double ret = (__riscv_vfmv_f_s_f64m1_f64(cur) * odd_prod) * tail;
    mem[idx] = ret;
    mem_valid[idx] = 1;
    return ret;
  }

  return 0.0;
}
