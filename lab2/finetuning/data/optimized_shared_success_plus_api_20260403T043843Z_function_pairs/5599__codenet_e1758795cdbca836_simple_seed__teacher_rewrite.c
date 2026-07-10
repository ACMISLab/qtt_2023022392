/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5599
 * Dataset record id: teacher::codenet_e1758795cdbca836_simple_seed::grounded_direct_v1
 * sample_id: codenet_e1758795cdbca836_simple_seed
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
int next(int *a, int keta){
  int i = 0;
  int total = 0;
  while(i < keta){
    int v = a[i];
    total += v;
    a[i] = v + 1;
    ++i;
  }
  return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int next(int *a, int keta)
{
  if (keta <= 0)
    return 0;

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
  vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

  int i = 0;
  while (i < keta) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(keta - i));
    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
    vsum = __riscv_vadd_vv_i32m1(vsum, va, vl);
    va = __riscv_vadd_vx_i32m1(va, 1, vl);
    __riscv_vse32_v_i32m1((int32_t *)(a + i), va, vl);
    i += (int)vl;
  }

  vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
  vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
  int32_t total = 0;
  __riscv_vse32_v_i32m1(&total, vred, (size_t)1);
  return (int)total;
}
