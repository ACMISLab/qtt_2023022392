/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2457
 * Dataset record id: teacher::codenet_592d2cf1a6d4a850_simple_seed::grounded_direct_v1
 * sample_id: codenet_592d2cf1a6d4a850_simple_seed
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
void simple_bisect_threshold64(const double *restrict a_in,
                               const double *restrict b_in,
                               const double *restrict target,
                               double *restrict a_out,
                               int n,
                               double eps)
{
  for (int i = 0; i < n; ++i) {
    double a = a_in[i];
    double diff = b_in[i] - a;

    int k = 0;
    while (k < 64) {
      diff *= 0.5;
      double m = a + diff;

      int active = (diff > eps);
      int update = active && (m < target[i]); /* !f(m) */
      a = update ? m : a;

      ++k;
    }

    a_out[i] = a;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_bisect_threshold64(const double *restrict a_in,
                               const double *restrict b_in,
                               const double *restrict target,
                               double *restrict a_out,
                               int n,
                               double eps)
{
    if (n <= 0) return;

    const double half = 0.5;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t va = __riscv_vle64_v_f64m1(a_in + i, vl);
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b_in + i, vl);
        vfloat64m1_t vt = __riscv_vle64_v_f64m1(target + i, vl);

        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vb, va, vl);

        for (int k = 0; k < 64; ++k) {
            vdiff = __riscv_vfmul_vf_f64m1(vdiff, half, vl);
            vfloat64m1_t vm = __riscv_vfadd_vv_f64m1(va, vdiff, vl);

            vbool64_t vactive = __riscv_vmfgt_vf_f64m1_b64(vdiff, eps, vl);
            vbool64_t vlt = __riscv_vmflt_vv_f64m1_b64(vm, vt, vl);
            vbool64_t vupd = __riscv_vmand_mm_b64(vactive, vlt, vl);

            va = __riscv_vmerge_vvm_f64m1(va, vm, vupd, vl);
        }

        __riscv_vse64_v_f64m1(a_out + i, va, vl);
        i += (int)vl;
    }
}
