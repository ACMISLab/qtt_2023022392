/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0756
 * Dataset record id: teacher::codenet_0de694986e72f12a_simple_seed::grounded_direct_v1
 * sample_id: codenet_0de694986e72f12a_simple_seed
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
double CalcEuclideanDistance_i32(const int *restrict x, const int *restrict y, int n, double *restrict out) {
  extern double sqrt(double);

  double d = 0.0;
  for (int i = 0; i < n; ++i) {
    double diff = (double)(x[i] - y[i]);
    d += diff * diff;
  }

  d = sqrt(d);
  if (out) out[0] = d;
  return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double CalcEuclideanDistance_i32(const int *restrict x, const int *restrict y, int n, double *restrict out)
{
    double sqrt(double);

    if (n <= 0) {
        if (out) out[0] = 0.0;
        return 0.0;
    }

    size_t remaining = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(remaining);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    int i = 0;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1(y + i, vl);
        vint32m1_t vdiff32 = __riscv_vsub_vv_i32m1(vx, vy, vl);

        vint64m2_t vdiff64 = __riscv_vsext_vf2_i64m2(vdiff32, vl);
        vfloat64m2_t vdiff = __riscv_vfcvt_f_x_v_f64m2(vdiff64, vl);
        vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vdiff, vdiff, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, vsq, vl);

        i += (int)vl;
        remaining -= vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, (size_t)1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);

    double sum = 0.0;
    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    __riscv_vse64_v_f64m1(&sum, vres, vl1);

    double d = sqrt(sum);
    if (out) out[0] = d;
    return d;
}
