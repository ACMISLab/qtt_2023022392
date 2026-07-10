/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5656
 * Dataset record id: teacher::codenet_e5bc1c2862728eb8_simple_seed::grounded_direct_v1
 * sample_id: codenet_e5bc1c2862728eb8_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n) {
    extern double sqrt(double);

    for (int idx = 0; idx < n; ++idx) {
        double x = in[idx];
        long long xi = (long long)x;

        int prime = (x == (double)xi) & (xi >= 2);
        prime &= (xi == 2) | ((xi & 1LL) != 0);

        long long pos = (xi > 0) ? xi : 0;
        long long limit = (long long)sqrt((double)pos);

        for (long long d = 3; d <= limit; d += 2) {
            prime &= ((xi % d) != 0);
        }

        out[idx] = prime ? 1.0 : 0.0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n)
{
    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - idx));

        vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + idx, vl);
        vint64m1_t vxi = __riscv_vfcvt_rtz_x_f_v_i64m1(vin, vl);

        vfloat64m1_t vxi_f = __riscv_vfcvt_f_x_v_f64m1(vxi, vl);
        vbool64_t m_int = __riscv_vmfeq_vv_f64m1_b64(vin, vxi_f, vl);
        vbool64_t m_ge2 = __riscv_vmsge_vx_i64m1_b64(vxi, (int64_t)2, vl);

        vbool64_t m_prime = __riscv_vmand_mm_b64(m_int, m_ge2, vl);

        vbool64_t m_eq2 = __riscv_vmseq_vx_i64m1_b64(vxi, (int64_t)2, vl);
        vint64m1_t vpar = __riscv_vand_vx_i64m1(vxi, (int64_t)1, vl);
        vbool64_t m_odd = __riscv_vmsne_vx_i64m1_b64(vpar, (int64_t)0, vl);
        vbool64_t m_odd_or_2 = __riscv_vmor_mm_b64(m_eq2, m_odd, vl);
        m_prime = __riscv_vmand_mm_b64(m_prime, m_odd_or_2, vl);

        vint64m1_t vpos = __riscv_vmax_vx_i64m1(vxi, (int64_t)0, vl);
        vfloat64m1_t vpos_f = __riscv_vfcvt_f_x_v_f64m1(vpos, vl);
        vfloat64m1_t vsqrt = __riscv_vfsqrt_v_f64m1(vpos_f, vl);
        vint64m1_t vlimit = __riscv_vfcvt_rtz_x_f_v_i64m1(vsqrt, vl);

        for (int64_t d = 3;; d += 2) {
            vbool64_t m_need =
                __riscv_vmand_mm_b64(m_prime, __riscv_vmsge_vx_i64m1_b64(vlimit, d, vl), vl);
            if (__riscv_vcpop_m_b64(m_need, vl) == 0) {
                break;
            }

            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vxi, d, vl);
            vbool64_t m_div = __riscv_vmseq_vx_i64m1_b64(vrem, (int64_t)0, vl);
            vbool64_t m_comp = __riscv_vmand_mm_b64(m_need, m_div, vl);
            m_prime = __riscv_vmand_mm_b64(m_prime, __riscv_vmnot_m_b64(m_comp, vl), vl);
        }

        vint64m1_t vout_i = __riscv_vmv_v_x_i64m1(0, vl);
        vout_i = __riscv_vadd_vx_i64m1_m(m_prime, vout_i, 1, vl);
        vfloat64m1_t vout = __riscv_vfcvt_f_x_v_f64m1(vout_i, vl);
        __riscv_vse64_v_f64m1(out + idx, vout, vl);

        idx += (int)vl;
    }
}
