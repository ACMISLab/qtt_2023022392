/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6344
 * Dataset record id: teacher::codenet_68b0edfcd362ab8f_simple_seed::skeleton_first_v1
 * sample_id: codenet_68b0edfcd362ab8f_simple_seed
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
void sol(const double *restrict a, double *restrict out, int n) {
  int i = 0;
  while (i < n) {
    double ai = a[i];
    int q = (int)ai;
    double qq = (double)q;
    double res = (q > 0) ? (qq * (qq + 1.0)) * (0.5 / ai) : 0.0;
    out[i] = res;
    ++i;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sol(const double *restrict a, double *restrict out, int n)
{
  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

    vfloat64m1_t vai = __riscv_vle64_v_f64m1(a + i, vl);

    vint64m1_t vq = __riscv_vfcvt_x_f_v_i64m1(vai, vl);
    vbool64_t mpos = __riscv_vmsgt_vx_i64m1_b64(vq, 0, vl);

    vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
    vfloat64m1_t vden = __riscv_vmerge_vvm_f64m1(vone, vai, mpos, vl);

    vfloat64m1_t vqq = __riscv_vfcvt_f_x_v_f64m1(vq, vl);
    vfloat64m1_t vprod = __riscv_vfmadd_vv_f64m1(vqq, vqq, vqq, vl);

    vfloat64m1_t vfrac = __riscv_vfrdiv_vf_f64m1(vden, 0.5, vl);
    vfloat64m1_t vres = __riscv_vfmul_vv_f64m1(vprod, vfrac, vl);

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vres = __riscv_vmerge_vvm_f64m1(vzero, vres, mpos, vl);

    __riscv_vse64_v_f64m1(out + i, vres, vl);
    i += (int)vl;
  }
}
