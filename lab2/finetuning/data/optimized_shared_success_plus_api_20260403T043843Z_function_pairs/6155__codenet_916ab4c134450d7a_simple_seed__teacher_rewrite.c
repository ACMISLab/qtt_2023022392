/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6155
 * Dataset record id: teacher::codenet_916ab4c134450d7a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_916ab4c134450d7a_simple_seed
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
void pro(const double *restrict x, double *restrict out, int n) {
  for (int idx = 0; idx < n; ++idx) {
    double xi = x[idx];
    double tot = 0.0;

    if (xi >= 1.0) {
      int m = (int)xi; /* matches the original loop's i<=x behavior for typical positive x */
      tot = (double)m * (double)(m + 1) * 0.5;
    }

    out[idx] = tot / xi;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pro(const double *restrict x, double *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vbool64_t ge1 = __riscv_vmfge_vf_f64m1_b64(vx, 1.0, vl);

        vint64m1_t vm = __riscv_vfcvt_x_f_v_i64m1(vx, vl);
        vfloat64m1_t vmd = __riscv_vfcvt_f_x_v_f64m1(vm, vl);
        vfloat64m1_t vmd1 = __riscv_vfadd_vf_f64m1(vmd, 1.0, vl);
        vfloat64m1_t vtri = __riscv_vfmul_vv_f64m1(vmd, vmd1, vl);
        vtri = __riscv_vfmul_vf_f64m1(vtri, 0.5, vl);

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vtot = __riscv_vmerge_vvm_f64m1(vzero, vtri, ge1, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vtot, vx, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (int)vl;
    }
}
