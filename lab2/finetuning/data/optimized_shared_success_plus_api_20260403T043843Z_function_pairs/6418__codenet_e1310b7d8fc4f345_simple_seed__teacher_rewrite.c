/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6418
 * Dataset record id: teacher::codenet_e1310b7d8fc4f345_simple_seed::skeleton_first_v1
 * sample_id: codenet_e1310b7d8fc4f345_simple_seed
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
double dist4(const double *restrict a, const double *restrict b, int n) {
    if (n <= 0) return 0.0;

    double maxv = a[0] - b[0];
    maxv = (maxv < 0.0) ? -maxv : maxv;

    for (int i = 1; i < n; ++i) {
        double d = a[i] - b[i];
        d = (d < 0.0) ? -d : d;
        maxv = (maxv < d) ? d : maxv;
    }

    return maxv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dist4(const double *restrict a, const double *restrict b, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    double maxv = a[0] - b[0];
    if (maxv < 0.0) {
        maxv = -maxv;
    }

    int i = 1;
    if (i < n) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(maxv, vlmax);

        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
            vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);

            vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(va, vb, vl);

            vbool64_t neg = __riscv_vmflt_vf_f64m1_b64(vd, 0.0, vl);
            vfloat64m1_t vneg = __riscv_vfneg_v_f64m1(vd, vl);
            vfloat64m1_t vabs = __riscv_vmerge_vvm_f64m1(vd, vneg, neg, vl);

            vbool64_t upd = __riscv_vmflt_vv_f64m1_b64(vmax, vabs, vl);
            vmax = __riscv_vmerge_vvm_f64m1(vmax, vabs, upd, vl);

            i += (int)vl;
        }

        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(maxv, vlmax);
        vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vlmax);
        maxv = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    return maxv;
}
