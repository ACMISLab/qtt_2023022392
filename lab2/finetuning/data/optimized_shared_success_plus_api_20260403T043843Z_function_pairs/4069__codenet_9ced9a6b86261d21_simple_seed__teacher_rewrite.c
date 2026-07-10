/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4069
 * Dataset record id: teacher::codenet_9ced9a6b86261d21_simple_seed::grounded_direct_v1
 * sample_id: codenet_9ced9a6b86261d21_simple_seed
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
void calc_digit_sums_f64(const long long *restrict in, double *restrict out, int n) {
  for (int i = 0; i < n; ++i) {
    long long x = in[i];
    double res = 0.0;
    while (x > 0) {
      res += (double)(x % 10);
      x /= 10;
    }
    out[i] = res;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc_digit_sums_f64(const long long *restrict in, double *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(in + i), vl);
        vx = __riscv_vmax_vx_i64m1(vx, 0, vl);

        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
        for (int iter = 0; iter < 19; ++iter) {
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vx, 10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vrem, vl);
            vx = __riscv_vdiv_vx_i64m1(vx, 10, vl);
        }

        vfloat64m1_t vres = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        __riscv_vse64_v_f64m1(out + i, vres, vl);

        i += (int)vl;
    }
}
