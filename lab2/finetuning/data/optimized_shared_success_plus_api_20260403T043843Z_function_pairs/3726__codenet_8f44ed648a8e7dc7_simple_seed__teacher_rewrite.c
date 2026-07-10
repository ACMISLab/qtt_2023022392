/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3726
 * Dataset record id: teacher::codenet_8f44ed648a8e7dc7_simple_seed::grounded_direct_v1
 * sample_id: codenet_8f44ed648a8e7dc7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int N(int in, int m, int *first, int second, int cols, int *data){
  int dec = 0;
  for(int i = 0; i < in; ++i){
    *first += m;
    int idx = (*first) * cols + second;
    if(data[idx]){
      ++dec;
      data[idx] = 0;
    }
  }
  return dec;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int N(int in, int m, int *first, int second, int cols, int *data)
{
  if (in <= 0) return 0;

  long stride = (long)m * (long)cols;
  if (stride == 0) {
    int dec = 0;
    for (int i = 0; i < in; ++i) {
      *first += m;
      int idx = (*first) * cols + second;
      if (data[idx]) {
        ++dec;
        data[idx] = 0;
      }
    }
    return dec;
  }

  int first0 = *first;
  long idx0 = (long)(first0 + m) * (long)cols + (long)second;
  int32_t *p = (int32_t *)data + idx0;

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)in);
  vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vlmax);
  vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlmax);
  vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
  vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);

  int remaining = in;
  if (stride == 1) {
    while (remaining >= (int)vlmax) {
      vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)p, vlmax);
      vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
      vuint32m1_t inc = __riscv_vmerge_vvm_u32m1(vzero_u32, vone, m_nz, vlmax);
      vcnt = __riscv_vadd_vv_u32m1(vcnt, inc, vlmax);
      __riscv_vse32_v_i32m1(p, vzero_i32, vlmax);
      p += (long)vlmax;
      remaining -= (int)vlmax;
    }
  } else {
    long stride_bytes = stride * (long)sizeof(int32_t);
    while (remaining >= (int)vlmax) {
      vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, stride_bytes, vlmax);
      vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
      vuint32m1_t inc = __riscv_vmerge_vvm_u32m1(vzero_u32, vone, m_nz, vlmax);
      vcnt = __riscv_vadd_vv_u32m1(vcnt, inc, vlmax);
      __riscv_vsse32_v_i32m1(p, stride_bytes, vzero_i32, vlmax);
      p += (long)vlmax * stride;
      remaining -= (int)vlmax;
    }
  }

  vuint32m1_t vdec = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero_u32, vlmax);
  unsigned dec = __riscv_vmv_x_s_u32m1_u32(vdec);
  for (int i = 0; i < remaining; ++i) {
    if (*p != 0) {
      dec += 1;
    }
    *p = 0;
    p += stride;
  }
  *first = first0 + in * m;
  return (int)dec;
}
