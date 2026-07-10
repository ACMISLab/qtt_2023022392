/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4180
 * Dataset record id: teacher::codenet_a07a2254b6f92316_simple_seed::grounded_direct_v1
 * sample_id: codenet_a07a2254b6f92316_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double rvv_simple_seed_fp_retry_v1(const float *P, const float *Q, int N, double K) {
    double ok = 1000000000001.0;
    double ng = -1.0;
    while (ok - ng > 1.0) {
        double mid = (ok + ng) * 0.5;
        double num = 0.0;
        for (int i = 0; i < N; ++i) {
            double qi = (double)Q[i];
            double diff = (double)P[i] * qi - mid;
            if (diff >= 0.0 && qi != 0.0) {
                num += __builtin_ceil(diff / qi);
            }
        }
        if (num > K) ng = mid;
        else ok = mid;
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_retry_v1(const float *P, const float *Q, int N, double K)
{
    double ok = 1000000000001.0;
    double ng = -1.0;
    size_t n = (N > 0) ? (size_t)N : 0;

    while (ok - ng > 1.0) {
        double mid = (ok + ng) * 0.5;

        long long num_ll = 0;
        if (n) {
            size_t vl = __riscv_vsetvl_e64m1(n);
            vuint64m1_t vidx = __riscv_vid_v_u64m1(vl);
            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);

            for (size_t i = 0; i < n; i += vl) {
                vuint64m1_t vpos = __riscv_vadd_vx_u64m1(vidx, (uint64_t)i, vl);
                vbool64_t m_tail = __riscv_vmsltu_vx_u64m1_b64(vpos, (uint64_t)n, vl);

                vfloat32mf2_t vP32 = __riscv_vle32_v_f32mf2_m(m_tail, P + i, vl);
                vfloat32mf2_t vQ32 = __riscv_vle32_v_f32mf2_m(m_tail, Q + i, vl);
                vfloat64m1_t vP64 = __riscv_vfwcvt_f_f_v_f64m1(vP32, vl);
                vfloat64m1_t vQ64 = __riscv_vfwcvt_f_f_v_f64m1(vQ32, vl);

                vfloat64m1_t vProd = __riscv_vfmul_vv_f64m1(vP64, vQ64, vl);
                vfloat64m1_t vDiff = __riscv_vfsub_vf_f64m1(vProd, mid, vl);

                vbool64_t m_ge0 = __riscv_vmfge_vf_f64m1_b64(vDiff, 0.0, vl);
                vbool64_t m_qnz = __riscv_vmfne_vf_f64m1_b64(vQ64, 0.0, vl);
                vbool64_t m = __riscv_vmand_mm_b64(m_tail, m_ge0, vl);
                m = __riscv_vmand_mm_b64(m, m_qnz, vl);

                vfloat64m1_t vDiv = __riscv_vfdiv_vv_f64m1_m(m, vDiff, vQ64, vl);
                vint64m1_t vTr = __riscv_vfcvt_rtz_x_f_v_i64m1(vDiv, vl);
                vfloat64m1_t vTrF = __riscv_vfcvt_f_x_v_f64m1(vTr, vl);
                vbool64_t m_inc = __riscv_vmfgt_vv_f64m1_b64(vDiv, vTrF, vl);
                vint64m1_t vCeil = __riscv_vadd_vx_i64m1_m(m_inc, vTr, 1, vl);

                vacc = __riscv_vadd_vv_i64m1_m(m, vacc, vCeil, vl);
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vres = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vl);
            num_ll = __riscv_vmv_x_s_i64m1_i64(vres);
        }

        double num = (double)num_ll;
        if (num > K)
            ng = mid;
        else
            ok = mid;
    }

    return ok;
}
