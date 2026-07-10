/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6902
 * Dataset record id: teacher::codenet_7e48e1ee7225a557_simple_seed::grounded_direct_v1
 * sample_id: codenet_7e48e1ee7225a557_simple_seed
 * split: val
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
int search(int h, const int *a, int *flag) {
  int t = 0;
  for (int i = 0; i < h; ++i) {
    int eq = (a[i] == a[i + 1]);
    flag[i] = eq;
    t += eq * a[i];
  }
  return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(int h, const int *a, int *flag)
{
  if (h <= 0) return 0;

  size_t vlmax = __riscv_vsetvl_e32m4((size_t)h);
  vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

  for (int i = 0; i < h;) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(h - i));

    vint32m4_t va = __riscv_vle32_v_i32m4((const int32_t *)(a + i), vl);
    vint32m4_t vb = __riscv_vle32_v_i32m4((const int32_t *)(a + i + 1), vl);

    vbool8_t meq = __riscv_vmseq_vv_i32m4_b8(va, vb, vl);

    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);

    vint32m4_t veq = __riscv_vmerge_vvm_i32m4(vzero, vone, meq, vl);
    __riscv_vse32_v_i32m4((int32_t *)(flag + i), veq, vl);

    vint32m4_t vsel = __riscv_vmerge_vvm_i32m4(vzero, va, meq, vl);
    vacc = __riscv_vadd_vv_i32m4(vacc, vsel, vl);

    i += (int)vl;
  }

  __riscv_vsetvl_e32m4(vlmax);
  vint32m1_t z = __riscv_vmv_v_x_i32m1(0, 1);
  vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, z, vlmax);
  return __riscv_vmv_x_s_i32m1_i32(red);
}
