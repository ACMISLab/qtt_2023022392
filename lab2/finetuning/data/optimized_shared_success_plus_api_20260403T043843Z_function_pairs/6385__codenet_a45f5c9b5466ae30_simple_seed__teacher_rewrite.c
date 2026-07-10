/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6385
 * Dataset record id: teacher::codenet_a45f5c9b5466ae30_simple_seed::skeleton_first_v1
 * sample_id: codenet_a45f5c9b5466ae30_simple_seed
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
void calc_digitsum_ratio_batch(const long long *restrict xs, double *restrict ys, int n) {
  int i = 0;
  while (i < n) {
    long long x = xs[i];
    long long xx = x;
    int sum = 0;
    while (xx) {
      sum += (int)(xx % 10);
      xx /= 10;
    }
    ys[i] = (double)x / (double)sum;
    ++i;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc_digitsum_ratio_batch(const long long *restrict xs, double *restrict ys, int n)
{
    if (n <= 0) return;

    int i = 0;
    const int64_t *px = (const int64_t *)xs;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        const int64_t *xptr = px + i;
        double *yptr = ys + i;

        vint64m1_t vx = __riscv_vle64_v_i64m1(xptr, vl);
        vint64m1_t vxx = vx;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        for (int iter = 0; iter < 19; ++iter) {
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vxx, 10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vrem, vl);
            vxx = __riscv_vdiv_vx_i64m1(vxx, 10, vl);
        }

        vfloat64m1_t vfx = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat64m1_t vfsum = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vyr = __riscv_vfdiv_vv_f64m1(vfx, vfsum, vl);
        __riscv_vse64_v_f64m1(yptr, vyr, vl);

        i += (int)vl;
    }
}
