/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6326
 * Dataset record id: teacher::codenet_3e9d073b8fe6ab9f_simple_seed::skeleton_first_v1
 * sample_id: codenet_3e9d073b8fe6ab9f_simple_seed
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
void normalizeAngle_deg_f64(int n, const double *restrict in_deg, double *restrict out_deg)
{
    for (int i = 0; i < n; ++i) {
        double a = in_deg[i]; /* degree */
        while (a < 0.0 || a > 360.0) {
            a += (a < 0.0) ? 360.0 : -360.0;
        }
        out_deg[i] = (a > 180.0) ? (360.0 - a) : a;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalizeAngle_deg_f64(int n, const double *restrict in_deg, double *restrict out_deg)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        const size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t va = __riscv_vle64_v_f64m1(in_deg + i, vl);

        vfloat64m1_t vq = __riscv_vfdiv_vf_f64m1(va, 360.0, vl);
        vint64m1_t qi = __riscv_vfcvt_rtz_x_f_v_i64m1(vq, vl);
        vfloat64m1_t qf = __riscv_vfcvt_f_x_v_f64m1(qi, vl);

        vfloat64m1_t vqf360 = __riscv_vfmul_vf_f64m1(qf, 360.0, vl);
        vfloat64m1_t r = __riscv_vfsub_vv_f64m1(va, vqf360, vl);

        vbool64_t mneg = __riscv_vmflt_vf_f64m1_b64(r, 0.0, vl);
        vfloat64m1_t rplus = __riscv_vfadd_vf_f64m1(r, 360.0, vl);
        r = __riscv_vmerge_vvm_f64m1(r, rplus, mneg, vl);

        vbool64_t mhi = __riscv_vmfgt_vf_f64m1_b64(r, 180.0, vl);
        vfloat64m1_t vneg = __riscv_vfmul_vf_f64m1(r, -1.0, vl);
        vfloat64m1_t v360minr = __riscv_vfadd_vf_f64m1(vneg, 360.0, vl);
        vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(r, v360minr, mhi, vl);

        __riscv_vse64_v_f64m1(out_deg + i, vout, vl);

        i += (int)vl;
    }
}
