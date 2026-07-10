/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2684
 * Dataset record id: teacher::codenet_62c3181c5a3e4c90_simple_seed::grounded_direct_v1
 * sample_id: codenet_62c3181c5a3e4c90_simple_seed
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
void reduce_pow2_scale_f32(float *a, int n){
  int i=0;
  while(i<n){
    float x=a[i], c=0.0f;
    int k=0;
    while(x>1.0f && k<64){ x*=0.5f; c+=1.0f; k++; }
    a[i]=x+0.001f*c;
    i++;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reduce_pow2_scale_f32(float *a, int n)
{
  if (n <= 0) {
    return;
  }

  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

    vfloat32m1_t vx = __riscv_vle32_v_f32m1(a + i, vl);
    vfloat32m1_t vc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

    vbool32_t active = __riscv_vmfgt_vf_f32m1_b32(vx, 1.0f, vl);
    for (int k = 0; k < 64; ++k) {
      if (__riscv_vcpop_m_b32(active, vl) == 0) {
        break;
      }
      vx = __riscv_vfmul_vf_f32m1_m(active, vx, 0.5f, vl);
      vc = __riscv_vfadd_vf_f32m1_m(active, vc, 1.0f, vl);
      active = __riscv_vmfgt_vf_f32m1_b32(vx, 1.0f, vl);
    }

    vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vc, 0.001f, vl);
    vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vx, vscaled, vl);
    __riscv_vse32_v_f32m1(a + i, vout, vl);
    i += (int)vl;
  }
}
