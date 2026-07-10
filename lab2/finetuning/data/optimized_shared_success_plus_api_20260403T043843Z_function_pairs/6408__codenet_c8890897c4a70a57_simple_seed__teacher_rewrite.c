/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6408
 * Dataset record id: teacher::codenet_c8890897c4a70a57_simple_seed::skeleton_first_v1
 * sample_id: codenet_c8890897c4a70a57_simple_seed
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
_Bool codenet_simple_seed_fp_v1_simple_seed(const double *restrict h, int n, long long a, long long b, long long k)
{
    const double temp = (double)b * (double)k;
    const double denom = (double)(a - b);
    _Bool ok = 1;

    for (int i = 0; i < n; ++i) {
        if (ok) {
            const double hi = h[i];
            if (hi > temp) {
                const double x = (hi - temp) / denom;
                long long dec = (long long)x;
                if ((double)dec < x) dec += 1;
                k -= dec;
            }
            if (k < 0) ok = 0;
        }
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool codenet_simple_seed_fp_v1_simple_seed(const double *restrict h, int n, long long a, long long b, long long k)
{
    const double temp = (double)b * (double)k;
    const double denom = (double)(a - b);

    if (n <= 0) {
        return 1;
    }

    if (denom > 0.0) {
        if (k < 0) {
            return 0;
        }

        const double inv_denom = 1.0 / denom;
        size_t vlmax = __riscv_vsetvlmax_e64m1();
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vh = __riscv_vle64_v_f64m1(h + i, vl);

            vbool64_t m_gt = __riscv_vmfgt_vf_f64m1_b64(vh, temp, vl);
            vfloat64m1_t vx = __riscv_vfsub_vf_f64m1(vh, temp, vl);
            vx = __riscv_vfmul_vf_f64m1(vx, inv_denom, vl);

            vint64m1_t vdec = __riscv_vfcvt_x_f_v_i64m1(vx, vl);
            vfloat64m1_t vdec_d = __riscv_vfcvt_f_x_v_f64m1(vdec, vl);
            vbool64_t m_inc = __riscv_vmflt_vv_f64m1_b64(vdec_d, vx, vl);
            vdec = __riscv_vadd_vx_i64m1_m(m_inc, vdec, 1, vl);
            vdec = __riscv_vmerge_vxm_i64m1(vdec, 0, m_gt, vl);

            vacc = __riscv_vadd_vv_i64m1(vacc, vdec, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e64m1(vlmax);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, z, vlmax);
        long tmp[1];
        __riscv_vse64_v_i64m1(tmp, red, (size_t)1);

        k -= (long long)tmp[0];
        return (k >= 0);
    }

    _Bool ok = 1;
    for (int i = 0; i < n; ++i) {
        if (ok) {
            const double hi = h[i];
            if (hi > temp) {
                const double x = (hi - temp) / denom;
                long long dec = (long long)x;
                if ((double)dec < x) {
                    dec += 1;
                }
                k -= dec;
            }
            if (k < 0) {
                ok = 0;
            }
        }
    }
    return ok;
}
