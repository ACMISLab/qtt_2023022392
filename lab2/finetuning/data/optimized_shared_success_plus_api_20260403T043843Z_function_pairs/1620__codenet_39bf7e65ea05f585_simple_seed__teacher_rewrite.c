/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1620
 * Dataset record id: teacher::codenet_39bf7e65ea05f585_simple_seed::grounded_direct_v1
 * sample_id: codenet_39bf7e65ea05f585_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int solve(int e, int *arr, int n) {
  int m = -1;
  for (int i = 0; i < n; ++i) {
    int newValue = arr[i] + e;
    arr[i] = newValue;
    if (m == -1 || newValue < m) m = newValue;
  }
  return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int e, int *arr, int n)
{
  if (n <= 0) return -1;

  int32_t *base = (int32_t *)arr;
  const int32_t addv = (int32_t)e;

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
  vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

    vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
    v = __riscv_vadd_vx_i32m1(v, addv, vl);
    __riscv_vse32_v_i32m1(base + i, v, vl);

    vmin_acc = __riscv_vmin_vv_i32m1_tu(vmin_acc, vmin_acc, v, vl);

    i += (int)vl;
  }

  vint32m1_t vmin_red = __riscv_vredmin_vs_i32m1_i32m1(
      vmin_acc, __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax), vlmax);
  return (int)__riscv_vmv_x_s_i32m1_i32(vmin_red);
}
