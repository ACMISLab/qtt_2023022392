/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2251
 * Dataset record id: teacher::codenet_515a6aea594b95eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_515a6aea594b95eb_simple_seed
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
void S_kernel(const int *restrict k_in, double *restrict out, int n) {
  int i = 0;
  while (i < n) {
    int k = k_in[i];
    int sum = 0;
    int t = k;
    while (t) {
      sum += t % 10;
      t /= 10;
    }
    out[i] = (double)k / (double)sum;
    ++i;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void S_kernel(const int *restrict k_in, double *restrict out, int n)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vk = __riscv_vle32_v_i32m1(k_in + i, vl);
        vint32m1_t vt = vk;
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int iter = 0; iter < 10; ++iter) {
            vint32m1_t vdig = __riscv_vrem_vx_i32m1(vt, 10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdig, vl);
            vt = __riscv_vdiv_vx_i32m1(vt, 10, vl);
        }

        vfloat64m2_t vk_d = __riscv_vfwcvt_f_x_v_f64m2(vk, vl);
        vfloat64m2_t vsum_d = __riscv_vfwcvt_f_x_v_f64m2(vsum, vl);
        vfloat64m2_t vout = __riscv_vfdiv_vv_f64m2(vk_d, vsum_d, vl);
        __riscv_vse64_v_f64m2(out + i, vout, vl);

        i += (int)vl;
    }
}
