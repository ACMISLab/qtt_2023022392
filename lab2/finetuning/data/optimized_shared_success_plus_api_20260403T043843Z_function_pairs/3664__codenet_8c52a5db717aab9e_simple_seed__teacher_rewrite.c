/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3664
 * Dataset record id: teacher::codenet_8c52a5db717aab9e_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c52a5db717aab9e_simple_seed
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
int solve(const int *y, const int *m, const int *d, int *out, int n) {
  int ret = 0;
  for (int i = 0; i < n; ++i) {
    int D = (y[i] % 3 != 0 && m[i] % 2 == 0) ? 19 : 20;
    out[i] = D - d[i] + 1;
    ret += out[i];
  }
  return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *y, const int *m, const int *d, int *out, int n)
{
  if (n <= 0) {
    return 0;
  }

  const size_t nsz = (size_t)n;
  const size_t vlmax = __riscv_vsetvl_e32m1(nsz);

  const int32_t *py = (const int32_t *)y;
  const int32_t *pm = (const int32_t *)m;
  const int32_t *pd = (const int32_t *)d;
  int32_t *pout = (int32_t *)out;

  vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
  const size_t vec_n = (vlmax == 0) ? 0 : (nsz / vlmax) * vlmax;

  for (size_t i = 0; i < vec_n; i += vlmax) {
    const size_t vl = vlmax;

    const vint32m1_t vy = __riscv_vle32_v_i32m1(py + i, vl);
    const vint32m1_t vm = __riscv_vle32_v_i32m1(pm + i, vl);
    const vint32m1_t vd = __riscv_vle32_v_i32m1(pd + i, vl);

    const vint32m1_t vq = __riscv_vdiv_vx_i32m1(vy, 3, vl);
    const vint32m1_t vr =
        __riscv_vsub_vv_i32m1(vy, __riscv_vmul_vx_i32m1(vq, 3, vl), vl);
    const vbool32_t my = __riscv_vmsne_vx_i32m1_b32(vr, 0, vl);

    const vint32m1_t vm1 = __riscv_vand_vx_i32m1(vm, 1, vl);
    const vbool32_t mm = __riscv_vmseq_vx_i32m1_b32(vm1, 0, vl);
    const vbool32_t mcond = __riscv_vmand_mm_b32(my, mm, vl);

    vint32m1_t vout =
        __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vd, -1, vl), 21, vl);
    vout = __riscv_vsub_vx_i32m1_m(mcond, vout, 1, vl);

    __riscv_vse32_v_i32m1(pout + i, vout, vl);
    vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);
  }

  const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
  const vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
  int32_t sum_buf[1];
  __riscv_vse32_v_i32m1(sum_buf, vres, 1);
  int ret = (int)sum_buf[0];

  for (size_t i = vec_n; i < nsz; ++i) {
    int D = ((y[i] % 3) != 0 && (m[i] % 2) == 0) ? 19 : 20;
    int oi = D - d[i] + 1;
    out[i] = oi;
    ret += oi;
  }

  return ret;
}
