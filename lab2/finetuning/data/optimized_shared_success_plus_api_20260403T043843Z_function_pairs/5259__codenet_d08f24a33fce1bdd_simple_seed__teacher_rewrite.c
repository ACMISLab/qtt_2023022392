/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5259
 * Dataset record id: teacher::codenet_d08f24a33fce1bdd_simple_seed::grounded_direct_v1
 * sample_id: codenet_d08f24a33fce1bdd_simple_seed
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
double CalcChebyshevDistance_f32(const float *restrict x, const float *restrict y, int n) {
  double d = 0.0;
  for (int i = 0; i < n; ++i) {
    double e = (double)x[i] - (double)y[i];
    e = (e >= 0.0) ? e : -e;
    d = (d >= e) ? d : e;
  }
  return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double CalcChebyshevDistance_f32(const float *restrict x, const float *restrict y, int n)
{
    if (n <= 0) return 0.0;

    const size_t N = (size_t)n;

    size_t vl_acc = __riscv_vsetvl_e32m1(N);
    __riscv_vsetvl_e64m2(vl_acc);
    vfloat64m2_t vmax = __riscv_vfmv_v_f_f64m2(0.0, vl_acc);

    size_t i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1(N - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

        __riscv_vsetvl_e64m2(vl);
        vfloat64m2_t vx64 = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
        vfloat64m2_t vy64 = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
        vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(vx64, vy64, vl);
        vfloat64m2_t vabs = __riscv_vfabs_v_f64m2(vdiff, vl);

        vmax = __riscv_vfmax_vv_f64m2(vmax, vabs, vl);
        i += vl;
    }

    __riscv_vsetvl_e64m1(1);
    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);

    __riscv_vsetvl_e64m2(vl_acc);
    vfloat64m1_t red = __riscv_vfredmax_vs_f64m2_f64m1(vmax, vzero1, vl_acc);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
