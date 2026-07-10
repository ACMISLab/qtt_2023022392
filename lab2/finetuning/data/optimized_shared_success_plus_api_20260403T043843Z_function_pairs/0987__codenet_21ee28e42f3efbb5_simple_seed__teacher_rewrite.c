/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0987
 * Dataset record id: teacher::codenet_21ee28e42f3efbb5_simple_seed::grounded_direct_v1
 * sample_id: codenet_21ee28e42f3efbb5_simple_seed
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
double max_abs_diff_if_p_minus1(const double *restrict x, const double *restrict y, int size, int p) {
  double res = 0.0, t;

  if (p == -1) {
    for (int i = 0; i < size; ++i) {
      double d = x[i] - y[i];
      t = (d < 0.0) ? -d : d;
      res = (t > res) ? t : res;
    }
  }

  return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_abs_diff_if_p_minus1(const double *restrict x, const double *restrict y, int size, int p)
{
    if (p != -1 || size <= 0) {
        return 0.0;
    }

    const size_t N = (size_t)size;
    size_t vlmax = __riscv_vsetvl_e64m1(N);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e64m1(N - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vd, vl);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vl);
        i += vl;
    }

    __riscv_vsetvl_e64m1(1);
    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);

    __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t red = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vzero1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
