/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4739
 * Dataset record id: teacher::codenet_b8471f1ddb192703_simple_seed::grounded_direct_v1
 * sample_id: codenet_b8471f1ddb192703_simple_seed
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
void cbrt_bs_f64(const double *restrict a, double *restrict out, double *restrict right, int n) {
    if (n <= 0) return;

    for (int i = 0; i < n; ++i) {
        out[i] = 0.0;
        right[i] = 2147483647.0;
    }

    for (int it = 0; it < 1000; ++it) {
        for (int i = 0; i < n; ++i) {
            double left = out[i];
            double r = right[i];
            double med = (left + r) * 0.5;
            double cal = med * med * med;
            int take_left = (cal < a[i]);
            out[i] = take_left ? med : left;
            right[i] = take_left ? r : med;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cbrt_bs_f64(const double *restrict a, double *restrict out, double *restrict right, int n)
{
    if (n <= 0) return;

    const double vmax = 2147483647.0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vleft = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vr = __riscv_vfmv_v_f_f64m1(vmax, vl);

        for (int it = 0; it < 1000; ++it) {
            vfloat64m1_t vmed = __riscv_vfadd_vv_f64m1(vleft, vr, vl);
            vmed = __riscv_vfmul_vf_f64m1(vmed, 0.5, vl);

            vfloat64m1_t vcal = __riscv_vfmul_vv_f64m1(vmed, vmed, vl);
            vcal = __riscv_vfmul_vv_f64m1(vcal, vmed, vl);

            vbool64_t take_left = __riscv_vmflt_vv_f64m1_b64(vcal, va, vl);
            vleft = __riscv_vmerge_vvm_f64m1(vleft, vmed, take_left, vl);
            vr = __riscv_vmerge_vvm_f64m1(vmed, vr, take_left, vl);
        }

        __riscv_vse64_v_f64m1(out + i, vleft, vl);
        __riscv_vse64_v_f64m1(right + i, vr, vl);
        i += (int)vl;
    }
}
