/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7212
 * Dataset record id: teacher::codenet_ec1a7e13f50e5b45_simple_seed::skeleton_first_v1
 * sample_id: codenet_ec1a7e13f50e5b45_simple_seed
 * split: val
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
void rvv_newton_nth_root_fp_seed(double *restrict x, const double *restrict A, int n, int N, double eps)
{
    for (int i = 0; i < n; ++i) {
        double xPre = x[i];
        double xK;
        double delX = eps + 1.0;

        while (delX > eps) {
            xK = ((N - 1.0) * xPre + A[i] / pow(xPre, (double)(N - 1))) / (double)N;
            delX = (xK > xPre) ? (xK - xPre) : (xPre - xK);
            xPre = xK;
        }

        x[i] = xK;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_newton_nth_root_fp_seed(double *restrict x, const double *restrict A, int n, int N, double eps)
{
    if (n <= 0) {
        return;
    }

    const double Nd = (double)N;
    const double invN = 1.0 / Nd;
    const double Nm1 = Nd - 1.0;
    const double eps_init = eps + 1.0;

    int exp0 = N - 1;
    int exp_abs = exp0 < 0 ? -exp0 : exp0;
    const int exp_neg = exp0 < 0;

    for (int i = 0; i < n; i += (int)__riscv_vsetvl_e64m1((size_t)(n - i))) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vxPre = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vA = __riscv_vle64_v_f64m1(A + i, vl);

        vfloat64m1_t vdelX = __riscv_vfmv_v_f_f64m1(eps_init, vl);
        vbool64_t active = __riscv_vmfgt_vf_f64m1_b64(vdelX, eps, vl);

        while (__riscv_vfirst_m_b64(active, vl) >= 0) {
            vfloat64m1_t vpow = __riscv_vfmv_v_f_f64m1(1.0, vl);
            vfloat64m1_t vbase = vxPre;

            int e = exp_abs;
            while (e) {
                if (e & 1) {
                    vpow = __riscv_vfmul_vv_f64m1(vpow, vbase, vl);
                }
                e >>= 1;
                if (e) {
                    vbase = __riscv_vfmul_vv_f64m1(vbase, vbase, vl);
                }
            }

            if (exp_neg) {
                vpow = __riscv_vfdiv_vf_f64m1(vpow, 1.0, vl);
            }

            vfloat64m1_t vterm = __riscv_vfdiv_vv_f64m1(vA, vpow, vl);
            vfloat64m1_t vNm1x = __riscv_vfmul_vf_f64m1(vxPre, Nm1, vl);
            vfloat64m1_t vnum = __riscv_vfadd_vv_f64m1(vNm1x, vterm, vl);
            vfloat64m1_t vxK = __riscv_vfmul_vf_f64m1(vnum, invN, vl);

            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vxK, vxPre, vl);
            vfloat64m1_t vdelX_new = __riscv_vfabs_v_f64m1(vdiff, vl);

            vxPre = __riscv_vmerge_vvm_f64m1(vxPre, vxK, active, vl);
            vdelX = __riscv_vmerge_vvm_f64m1(vdelX, vdelX_new, active, vl);
            active = __riscv_vmfgt_vf_f64m1_b64(vdelX, eps, vl);
        }

        __riscv_vse64_v_f64m1(x + i, vxPre, vl);
    }
}
