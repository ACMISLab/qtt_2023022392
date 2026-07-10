/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5729
 * Dataset record id: teacher::codenet_eb1b3695f51e6c54_simple_seed::grounded_direct_v1
 * sample_id: codenet_eb1b3695f51e6c54_simple_seed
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
void sq_binary_search_fp(const double *restrict x, double *restrict out, int n) {
    const double eps = 1e-12;
    int i = 0;
    while (i < n) {
        const double xi = x[i];
        double s = 0.0;
        double e = xi;
        double mid = 0.0;
        while (e - s >= eps) {
            mid = (s + e) * 0.5;
            const int le = (mid * mid <= xi);
            s = le ? mid : s;
            e = le ? e : (mid - eps);
        }
        out[i] = s;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sq_binary_search_fp(const double *restrict x, double *restrict out, int n)
{
    const double eps = 1e-12;
    int i = 0;
    while (i < n) {
        __SIZE_TYPE__ vl = __riscv_vsetvl_e64m1((__SIZE_TYPE__)(n - i));
        vfloat64m1_t vxi = __riscv_vle64_v_f64m1(x + i, vl);

        vfloat64m1_t vs = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t ve = vxi;

        vfloat64m1_t veps = __riscv_vfmv_v_f_f64m1(eps, vl);
        vfloat64m1_t vhalf = __riscv_vfmv_v_f_f64m1(0.5, vl);

        for (int iter = 0; iter < 128; ++iter) {
            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(ve, vs, vl);
            vbool64_t m_active = __riscv_vmfge_vv_f64m1_b64(vdiff, veps, vl);

            vfloat64m1_t vmid =
                __riscv_vfmul_vv_f64m1(__riscv_vfadd_vv_f64m1(vs, ve, vl), vhalf, vl);
            vfloat64m1_t vmidsq = __riscv_vfmul_vv_f64m1(vmid, vmid, vl);

            vbool64_t m_le = __riscv_vmfle_vv_f64m1_b64(vmidsq, vxi, vl);
            vbool64_t m_up_s = __riscv_vmand_mm_b64(m_active, m_le, vl);
            vbool64_t m_up_e =
                __riscv_vmand_mm_b64(m_active, __riscv_vmnot_m_b64(m_le, vl), vl);

            vs = __riscv_vmerge_vvm_f64m1(vs, vmid, m_up_s, vl);

            vfloat64m1_t vmid_minus_eps = __riscv_vfsub_vv_f64m1(vmid, veps, vl);
            ve = __riscv_vmerge_vvm_f64m1(ve, vmid_minus_eps, m_up_e, vl);
        }

        __riscv_vse64_v_f64m1(out + i, vs, vl);
        i += (int)vl;
    }
}
