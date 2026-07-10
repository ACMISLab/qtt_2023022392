/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5548
 * Dataset record id: teacher::codenet_dd06296fb786a953_simple_seed::grounded_direct_v1
 * sample_id: codenet_dd06296fb786a953_simple_seed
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
void prob_simple_seed_fp_v1_simple_seed(int n, const int *restrict i_in, const int *restrict k_in, float *restrict out)
{
  int idx = 0;
  while (idx < n)
  {
    int i = i_in[idx];
    int k = k_in[idx];
    int cnt = 0;
    while (i < k)
    {
      i *= 2;
      cnt++;
    }
    out[idx] = (float)cnt;
    idx++;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prob_simple_seed_fp_v1_simple_seed(int n, const int *restrict i_in, const int *restrict k_in, float *restrict out)
{
  int idx = 0;
  while (idx < n)
  {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

    vint32m1_t vi = __riscv_vle32_v_i32m1((const int32_t *)(i_in + idx), vl);
    vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(k_in + idx), vl);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

    vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vi, vk, vl);
    while (__riscv_vcpop_m_b32(m, vl) != 0)
    {
      vint32m1_t vi2 = __riscv_vmul_vx_i32m1(vi, 2, vl);
      vint32m1_t vcnt2 = __riscv_vadd_vx_i32m1(vcnt, 1, vl);

      vi = __riscv_vmerge_vvm_i32m1(vi, vi2, m, vl);
      vcnt = __riscv_vmerge_vvm_i32m1(vcnt, vcnt2, m, vl);

      m = __riscv_vmslt_vv_i32m1_b32(vi, vk, vl);
    }

    vfloat32m1_t vf = __riscv_vfcvt_f_x_v_f32m1(vcnt, vl);
    __riscv_vse32_v_f32m1(out + idx, vf, vl);

    idx += (int)vl;
  }
}
