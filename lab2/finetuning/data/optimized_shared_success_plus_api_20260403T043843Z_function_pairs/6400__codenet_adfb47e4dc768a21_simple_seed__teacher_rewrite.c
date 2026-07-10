/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6400
 * Dataset record id: teacher::codenet_adfb47e4dc768a21_simple_seed::skeleton_first_v1
 * sample_id: codenet_adfb47e4dc768a21_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(int n, const double *restrict v, const int *restrict t, double *restrict lim) {
  int nowt = 0;
  for (int i = 0; i < n; ++i) {
    double nowv = v[i];
    for (int j = 0; j <= nowt; ++j) {
      int idx = nowt - j;
      double cur = lim[idx];
      lim[idx] = (cur < nowv) ? cur : nowv;
      nowv += 0.5;
    }
    double vi = v[i];
    for (int j = nowt; j <= nowt + t[i] * 2; ++j) {
      double cur = lim[j];
      lim[j] = (cur < vi) ? cur : vi;
    }
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(int n, const double *restrict v, const int *restrict t, double *restrict lim)
{
  for (int i = 0; i < n; ++i) {
    double vi = v[i];

    double cur0 = lim[0];
    lim[0] = (cur0 < vi) ? cur0 : vi;

    int end = t[i] * 2;
    if (end > 0) {
      int j = 1;
      while (j <= end) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(end - j + 1));
        vfloat64m1_t vcur = __riscv_vle64_v_f64m1(lim + j, vl);
        vfloat64m1_t vvi = __riscv_vfmv_v_f_f64m1(vi, vl);
        vbool64_t m_lt = __riscv_vmflt_vf_f64m1_b64(vcur, vi, vl);
        vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(vvi, vcur, m_lt, vl);
        __riscv_vse64_v_f64m1(lim + j, vout, vl);
        j += (int)vl;
      }
    }
  }
}
