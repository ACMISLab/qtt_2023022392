/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2222
 * Dataset record id: teacher::codenet_50846670083acf49_simple_seed::grounded_direct_v1
 * sample_id: codenet_50846670083acf49_simple_seed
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
void prime_factorization(const float *in, float *out, int n, float scale) {
  int i = 0;
  while (i < n) {
    float x = in[i];
    float ax = (x < 0.0f) ? -x : x;
    out[i] = x * scale + ax;
    i++;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_factorization(const float *in, float *out, int n, float scale)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vabs = __riscv_vfsgnjx_vv_f32m1(vx, vx, vl);
        vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vx, scale, vl);
        vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vscaled, vabs, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
