/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1794
 * Dataset record id: teacher::codenet_4057e5294f6d0055_simple_seed::grounded_direct_v1
 * sample_id: codenet_4057e5294f6d0055_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int len)
{
  double sqrt(double);

  for (int idx = 0; idx < len; ++idx) {
    int n = (int)in[idx];
    int is_prime = 1;

    if (n % 2 == 0) {  /* 2 以外の偶数は素数ではない */
      is_prime = 0;
    } else {
      double square_root = sqrt((double)n);
      for (int i = 3; i <= square_root; i += 2) {
        is_prime = is_prime && (n % i != 0);
      }
    }

    out[idx] = is_prime ? 1.0f : 0.0f;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int len)
{
  for (int idx = 0; idx < len; ) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));

    vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
    vint32m1_t vn = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

    vint32m1_t vodd = __riscv_vand_vx_i32m1(vn, 1, vl);
    vbool32_t odd_mask = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
    vbool32_t active = odd_mask;

    for (int d = 3; d <= 46340; d += 2) {
      int d2 = d * d;
      vbool32_t ge_mask = __riscv_vmsge_vx_i32m1_b32(vn, d2, vl);
      vbool32_t do_mask = __riscv_vmand_mm_b32(active, ge_mask, vl);
      if (__riscv_vcpop_m_b32(do_mask, vl) == 0) {
        break;
      }

      vint32m1_t vrem = __riscv_vrem_vx_i32m1(vn, d, vl);
      vbool32_t div_mask = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
      vbool32_t clear_mask = __riscv_vmand_mm_b32(do_mask, div_mask, vl);
      active = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(clear_mask, vl), vl);
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    __riscv_vse32_v_f32m1(out + idx, vzero, vl);
    vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
    __riscv_vse32_v_f32m1_m(active, out + idx, vone, vl);

    idx += (int)vl;
  }
}
