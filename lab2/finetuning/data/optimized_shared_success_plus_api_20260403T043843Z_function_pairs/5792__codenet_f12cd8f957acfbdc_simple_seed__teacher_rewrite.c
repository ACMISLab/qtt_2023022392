/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5792
 * Dataset record id: teacher::codenet_f12cd8f957acfbdc_simple_seed::grounded_direct_v1
 * sample_id: codenet_f12cd8f957acfbdc_simple_seed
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
int get_num(int k, const int *restrict W, const double *restrict X, int N, double L, double T) {
    long long cnt = 0;
    const int wk = W[k];
    const double xk = X[k];
    const double halfL = L * 0.5;

    for (int i = 0; i < N; i++) {
        const int wi = W[i];
        const double xi = X[i];

        const int same_dir = (wk == wi);
        const int gt = (xi > xk);

        const double t1 = gt ? ((xi - xk) * 0.5) : ((xi + L - xk) * 0.5);
        const double t0 = gt ? ((L - xi + xk) * 0.5) : ((xk - xi) * 0.5);
        const double t = (wk == 1) ? t1 : t0;

        const int ok = (!same_dir) && (T >= t);
        const long long add = ok ? ((long long)((T - t) / halfL) + 1LL) : 0LL;

        cnt += add;
        cnt %= (long long)N;
    }

    long long ret = (long long)k;
    if (wk == 1) ret = (ret + cnt) % (long long)N;
    return (int)ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_num(int k, const int *restrict W, const double *restrict X, int N, double L, double T)
{
    const int wk = W[k];
    const double xk = X[k];
    const double halfL = L * 0.5;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0LL, vlmax);

    if (wk == 1) {
        const double add_c = L - xk;
        for (int i = 0; i < N; ) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(N - i));

            vfloat64m2_t vxi = __riscv_vle64_v_f64m2(X + i, vl);
            vbool32_t m_gt = __riscv_vmfgt_vf_f64m2_b32(vxi, xk, vl);

            vfloat64m2_t vt_gt = __riscv_vfsub_vf_f64m2(vxi, xk, vl);
            vt_gt = __riscv_vfmul_vf_f64m2(vt_gt, 0.5, vl);

            vfloat64m2_t vt_le = __riscv_vfadd_vf_f64m2(vxi, add_c, vl);
            vt_le = __riscv_vfmul_vf_f64m2(vt_le, 0.5, vl);

            vfloat64m2_t vt = __riscv_vmerge_vvm_f64m2(vt_gt, vt_le, m_gt, vl);

            vint32m1_t vwi = __riscv_vle32_v_i32m1(W + i, vl);
            vbool32_t m_same = __riscv_vmseq_vx_i32m1_b32(vwi, wk, vl);
            vbool32_t m_opp = __riscv_vmnot_m_b32(m_same, vl);
            vbool32_t m_time = __riscv_vmfle_vf_f64m2_b32(vt, T, vl);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_opp, m_time, vl);

            vfloat64m2_t vdiff = __riscv_vfrsub_vf_f64m2(vt, T, vl);
            vfloat64m2_t vqf = __riscv_vfdiv_vf_f64m2(vdiff, halfL, vl);
            vint64m2_t vq = __riscv_vfcvt_x_f_v_i64m2(vqf, vl);
            vq = __riscv_vadd_vx_i64m2(vq, 1LL, vl);

            vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0LL, vl);
            vint64m2_t vq_masked = __riscv_vmerge_vvm_i64m2(vq, vzero, m_ok, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vq_masked, vl);

            i += (int)vl;
        }
    } else {
        const double add_c = xk + L;
        for (int i = 0; i < N; ) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(N - i));

            vfloat64m2_t vxi = __riscv_vle64_v_f64m2(X + i, vl);
            vbool32_t m_gt = __riscv_vmfgt_vf_f64m2_b32(vxi, xk, vl);

            vfloat64m2_t vt_gt = __riscv_vfrsub_vf_f64m2(vxi, add_c, vl);
            vt_gt = __riscv_vfmul_vf_f64m2(vt_gt, 0.5, vl);

            vfloat64m2_t vt_le = __riscv_vfrsub_vf_f64m2(vxi, xk, vl);
            vt_le = __riscv_vfmul_vf_f64m2(vt_le, 0.5, vl);

            vfloat64m2_t vt = __riscv_vmerge_vvm_f64m2(vt_gt, vt_le, m_gt, vl);

            vint32m1_t vwi = __riscv_vle32_v_i32m1(W + i, vl);
            vbool32_t m_same = __riscv_vmseq_vx_i32m1_b32(vwi, wk, vl);
            vbool32_t m_opp = __riscv_vmnot_m_b32(m_same, vl);
            vbool32_t m_time = __riscv_vmfle_vf_f64m2_b32(vt, T, vl);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_opp, m_time, vl);

            vfloat64m2_t vdiff = __riscv_vfrsub_vf_f64m2(vt, T, vl);
            vfloat64m2_t vqf = __riscv_vfdiv_vf_f64m2(vdiff, halfL, vl);
            vint64m2_t vq = __riscv_vfcvt_x_f_v_i64m2(vqf, vl);
            vq = __riscv_vadd_vx_i64m2(vq, 1LL, vl);

            vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0LL, vl);
            vint64m2_t vq_masked = __riscv_vmerge_vvm_i64m2(vq, vzero, m_ok, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vq_masked, vl);

            i += (int)vl;
        }
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0LL, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
    long long cnt = __riscv_vmv_x_s_i64m1_i64(vsum);
    cnt %= (long long)N;

    long long ret = (long long)k;
    if (wk == 1) ret = (ret + cnt) % (long long)N;
    return (int)ret;
}
