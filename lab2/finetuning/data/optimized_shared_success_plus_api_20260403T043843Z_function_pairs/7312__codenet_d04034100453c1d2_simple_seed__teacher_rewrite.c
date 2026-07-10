/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7312
 * Dataset record id: teacher::codenet_d04034100453c1d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_d04034100453c1d2_simple_seed
 * split: test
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
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict nums, float *restrict out, int n)
{
  for (int idx = 0; idx < n; ++idx) {
    long long num = (long long)nums[idx];

    unsigned int is_prime = (num >= 2);
    is_prime &= (unsigned int)((num == 2) || ((num & 1LL) != 0));

    double sqrt_num = __builtin_sqrt((double)num);
    for (long long d = 3; (double)d <= sqrt_num; d += 2) {
      is_prime &= (unsigned int)((num % d) != 0);
    }

    out[idx] = is_prime ? 1.0f : 0.0f;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict nums, float *restrict out, int n)
{
  for (int i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

    vfloat32m1_t vnums_f = __riscv_vle32_v_f32m1(nums + i, vl);
    vint64m2_t vnum = __riscv_vfwcvt_rtz_x_f_v_i64m2(vnums_f, vl);

    vbool32_t m_ge2 = __riscv_vmsge_vx_i64m2_b32(vnum, 2LL, vl);
    vint64m2_t vnum_and1 = __riscv_vand_vx_i64m2(vnum, 1LL, vl);
    vbool32_t m_odd = __riscv_vmsne_vx_i64m2_b32(vnum_and1, 0LL, vl);
    vbool32_t m_eq2 = __riscv_vmseq_vx_i64m2_b32(vnum, 2LL, vl);
    vbool32_t m_eq2_or_odd = __riscv_vmor_mm_b32(m_eq2, m_odd, vl);
    vbool32_t m_prime = __riscv_vmand_mm_b32(m_ge2, m_eq2_or_odd, vl);

    vfloat64m2_t vnum_d = __riscv_vfcvt_f_x_v_f64m2(vnum, vl);
    vfloat64m2_t vsqrt = __riscv_vfsqrt_v_f64m2(vnum_d, vl);

    long long max_num = 0;
    for (size_t j = 0; j < vl; ++j) {
      long long num_s = (long long)nums[i + (int)j];
      if (num_s > max_num) {
        max_num = num_s;
      }
    }
    long long max_sqrt = (max_num >= 0) ? (long long)__builtin_sqrt((double)max_num) : 0;

    for (long long d = 3; d <= max_sqrt; d += 2) {
      vbool32_t m_sqrt_ge = __riscv_vmfge_vf_f64m2_b32(vsqrt, (double)d, vl);
      vbool32_t m_do = __riscv_vmand_mm_b32(m_prime, m_sqrt_ge, vl);

      vint64m2_t vrem = __riscv_vrem_vx_i64m2_m(m_do, vnum, d, vl);
      vbool32_t m_div = __riscv_vmseq_vx_i64m2_b32(vrem, 0LL, vl);
      m_div = __riscv_vmand_mm_b32(m_div, m_do, vl);
      m_prime = __riscv_vmandn_mm_b32(m_prime, m_div, vl);
    }

    vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero, vone, m_prime, vl);
    __riscv_vse32_v_f32m1(out + i, vout, vl);
    i += (int)vl;
  }
}
