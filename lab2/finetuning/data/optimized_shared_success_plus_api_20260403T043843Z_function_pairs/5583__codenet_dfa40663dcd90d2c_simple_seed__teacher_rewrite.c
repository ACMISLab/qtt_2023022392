/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5583
 * Dataset record id: teacher::codenet_dfa40663dcd90d2c_simple_seed::grounded_direct_v1
 * sample_id: codenet_dfa40663dcd90d2c_simple_seed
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
void is_prime_flag_f32(const int *restrict nums, float *restrict out, int n) {
  extern double sqrt(double);
  for (int idx = 0; idx < n; ++idx) {
    int num = nums[idx];
    double l = sqrt((double)num);
    int prime = 1;
    for (int i = 2; (double)i <= l; ++i) {
      prime &= (num % i) != 0;
    }
    out[idx] = (float)prime;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime_flag_f32(const int *restrict nums, float *restrict out, int n)
{
    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        int max_num = nums[idx];
        for (size_t j = 1; j < vl; ++j) {
            int v = nums[idx + (int)j];
            if (v > max_num) max_num = v;
        }

        vint32m1_t vnum = __riscv_vle32_v_i32m1(nums + idx, vl);
        vbool32_t prime = __riscv_vmseq_vv_i32m1_b32(vnum, vnum, vl);

        for (int d = 2; (long long)d * (long long)d <= (long long)max_num; ++d) {
            int d2 = d * d;
            vbool32_t active = __riscv_vmsge_vx_i32m1_b32(vnum, d2, vl);
            vint32m1_t rem = __riscv_vrem_vx_i32m1(vnum, d, vl);
            vbool32_t divisible = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vbool32_t kill = __riscv_vmand_mm_b32(active, divisible, vl);
            prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(kill, vl), vl);
        }

        vfloat32m1_t vf = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vf = __riscv_vfmerge_vfm_f32m1(vf, 1.0f, prime, vl);
        __riscv_vse32_v_f32m1(out + idx, vf, vl);
        idx += (int)vl;
    }
}
