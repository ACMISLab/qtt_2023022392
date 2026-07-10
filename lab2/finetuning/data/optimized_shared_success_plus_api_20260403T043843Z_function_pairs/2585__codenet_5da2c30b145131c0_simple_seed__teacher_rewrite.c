/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2585
 * Dataset record id: teacher::codenet_5da2c30b145131c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_5da2c30b145131c0_simple_seed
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
int solve_rvv_seed_fp(long long N, float *restrict out, int max_out) {
  extern double sqrt(double);
  extern double ceil(double);

  int count = 0;

  while (N > 0) {
    double dn = (double)N;
    long long i = (long long)ceil((sqrt(1.0 + 8.0 * dn) - 1.0) * 0.5);

    if (count < max_out) {
      out[count] = (float)i;
    }

    N -= i;
    count++;
  }

  int stored = (count < max_out) ? count : max_out;
  for (int l = 0, r = stored - 1; l < r; ++l, --r) {
    float tmp = out[l];
    out[l] = out[r];
    out[r] = tmp;
  }

  return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_rvv_seed_fp(long long N, float *restrict out, int max_out)
{
double sqrt(double);
double ceil(double);

  int count = 0;

  while (N > 0) {
    double dn = (double)N;
    long long i = (long long)ceil((sqrt(1.0 + 8.0 * dn) - 1.0) * 0.5);

    if (count < max_out) {
      out[count] = (float)i;
    }

    N -= i;
    count++;
  }

  int stored = (count < max_out) ? count : max_out;
  if (stored > 1) {
    int l = 0;
    int r = stored - 1;

    while (l < r) {
      size_t pairs = (size_t)((r - l + 1) / 2);
      if (pairs == 0) {
        break;
      }

      size_t vl = __riscv_vsetvl_e32m1(pairs);

      float *left_ptr = out + l;
      float *right_ptr = out + (r - (int)vl + 1);

      vfloat32m1_t vleft = __riscv_vle32_v_f32m1(left_ptr, vl);
      vfloat32m1_t vright = __riscv_vle32_v_f32m1(right_ptr, vl);

      vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
      vuint32m1_t vlast = __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
      vuint32m1_t rev = __riscv_vsub_vv_u32m1(vlast, vid, vl);

      vfloat32m1_t vleft_rev = __riscv_vrgather_vv_f32m1(vleft, rev, vl);
      vfloat32m1_t vright_rev = __riscv_vrgather_vv_f32m1(vright, rev, vl);

      __riscv_vse32_v_f32m1(left_ptr, vright_rev, vl);
      __riscv_vse32_v_f32m1(right_ptr, vleft_rev, vl);

      l += (int)vl;
      r -= (int)vl;
    }
  }

  return count;
}
