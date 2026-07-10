/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5052
 * Dataset record id: teacher::codenet_c5e733d8e0e5a728_simple_seed::grounded_direct_v1
 * sample_id: codenet_c5e733d8e0e5a728_simple_seed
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
int next(const int *arr, int *out, int n){
  int i = 0;
  int count = 0;
  while (i < n) {
    int v = arr[i];
    int inc = v >= 0;
    out[i] = v + inc;
    count += inc;
    i++;
  }
  return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int next(const int *arr, int *out, int n)
{
  if (n <= 0) return 0;

  const size_t kCap = 16;
  size_t vl = __riscv_vsetvl_e32m1(kCap);

  vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

  int i = 0;
  int vec_end = n - (n % (int)vl);
  for (; i < vec_end; i += (int)vl) {
    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
    vbool32_t m = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
    vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);

    __riscv_vse32_v_i32m1((int32_t *)(out + i), __riscv_vadd_vv_i32m1(v, vinc, vl), vl);
    vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
  }

  int tail = 0;
  for (; i < n; ++i) {
    int v = arr[i];
    int inc = (v >= 0);
    out[i] = v + inc;
    tail += inc;
  }

  vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vl);
  vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vl);
  int count = __riscv_vmv_x_s_i32m1_i32(vred);
  return count + tail;
}
