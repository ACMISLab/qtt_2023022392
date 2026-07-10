/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6170
 * Dataset record id: teacher::codenet_9dbd49ab538da882_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9dbd49ab538da882_simple_seed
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
int nextA(int a, int l){
  if (l <= 0) return 0;
  int min = 9;
  int max = 0;
  int *pa = &a;
  for (int i = 0; i < l; ++i) {
    int digit = *(pa + 0) % 10;
    if (digit < min) min = digit;
    if (digit > max) max = digit;
    *(pa + 0) /= 10;
  }
  return max - min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int nextA(int a, int l)
{
  if (l <= 0) return 0;

  const size_t ll = (size_t)l;
  size_t vl = __riscv_vsetvl_e32m1(ll);

  vint32m1_t vmin = __riscv_vmv_v_x_i32m1(9, vl);
  vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vl);

  int t = a;
  size_t i = 0;
  int min_tail = 9;
  int max_tail = 0;

  for (; i + vl <= ll; i += vl) {
    int32_t buf[vl];
    for (size_t j = 0; j < vl; ++j) {
      buf[j] = (int32_t)(t % 10);
      t /= 10;
    }

    vint32m1_t v = __riscv_vle32_v_i32m1(buf, vl);
    vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
    vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
  }

  for (; i < ll; ++i) {
    int digit = t % 10;
    if (digit < min_tail) min_tail = digit;
    if (digit > max_tail) max_tail = digit;
    t /= 10;
  }

  vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(9, vl);
  vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(0, vl);
  int min_vec = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(vmin, vmin_init, vl));
  int max_vec = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmax, vmax_init, vl));

  int minv = (min_tail < min_vec) ? min_tail : min_vec;
  int maxv = (max_tail > max_vec) ? max_tail : max_vec;
  return maxv - minv;
}
