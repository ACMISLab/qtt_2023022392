/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6297
 * Dataset record id: teacher::codenet_0dab0fde4b41abda_simple_seed::skeleton_first_v1
 * sample_id: codenet_0dab0fde4b41abda_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict ft,
                                            const double *restrict tt,
                                            const double *restrict v,
                                            int n,
                                            double T,
                                            double prev)
{
    double res = 0.0;

    for (double i = 0.5; i <= T; i += 0.5) {
        double minu = 100.0;

        for (int j = 0; j <= n + 1; ++j) {
            double cand0 = (j >= 1 && ft[j] <= i && i <= tt[j]) ? v[j] : minu;
            minu = (cand0 < minu) ? cand0 : minu;

            double cand1 = (tt[j] < i) ? (v[j] + (i - tt[j])) : minu;
            minu = (cand1 < minu) ? cand1 : minu;

            double cand2 = (j >= 1 && i < ft[j]) ? (v[j] + (ft[j] - i)) : minu;
            minu = (cand2 < minu) ? cand2 : minu;
        }

        res += (prev + minu) * 0.25;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict ft, const double *restrict tt, const double *restrict v, int n, double T, double prev)
{
    double res = 0.0;

    for (double i = 0.5; i <= T; i += 0.5) {
        double minu = 100.0;
        int last = n + 1;

        if (last >= 0) {
            if (tt[0] < i) {
                double cand = v[0] + (i - tt[0]);
                if (cand < minu) minu = cand;
            }

            if (last >= 1) {
                const size_t vlmax = __riscv_vsetvlmax_e64m1();
                vfloat64m1_t vmin_acc = __riscv_vfmv_v_f_f64m1(minu, vlmax);

                for (int j = 1; j <= last; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(last - j + 1));

                    vfloat64m1_t vft = __riscv_vle64_v_f64m1(ft + j, vl);
                    vfloat64m1_t vtt = __riscv_vle64_v_f64m1(tt + j, vl);
                    vfloat64m1_t vv0 = __riscv_vle64_v_f64m1(v + j, vl);

                    vbool64_t m_ft_le_i = __riscv_vmfle_vf_f64m1_b64(vft, i, vl);
                    vbool64_t m_tt_ge_i = __riscv_vmfge_vf_f64m1_b64(vtt, i, vl);
                    vbool64_t m_inside = __riscv_vmand_mm_b64(m_ft_le_i, m_tt_ge_i, vl);

                    vfloat64m1_t cand0 = __riscv_vmerge_vvm_f64m1(vmin_acc, vv0, m_inside, vl);
                    vmin_acc = __riscv_vfmin_vv_f64m1(vmin_acc, cand0, vl);

                    vbool64_t m_tt_lt_i = __riscv_vmflt_vf_f64m1_b64(vtt, i, vl);
                    vfloat64m1_t d1 = __riscv_vfrsub_vf_f64m1(vtt, i, vl);
                    vfloat64m1_t cand1_val = __riscv_vfadd_vv_f64m1(vv0, d1, vl);
                    vfloat64m1_t cand1 = __riscv_vmerge_vvm_f64m1(vmin_acc, cand1_val, m_tt_lt_i, vl);
                    vmin_acc = __riscv_vfmin_vv_f64m1(vmin_acc, cand1, vl);

                    vbool64_t m_i_lt_ft = __riscv_vmfgt_vf_f64m1_b64(vft, i, vl);
                    vfloat64m1_t d2 = __riscv_vfsub_vf_f64m1(vft, i, vl);
                    vfloat64m1_t cand2_val = __riscv_vfadd_vv_f64m1(vv0, d2, vl);
                    vfloat64m1_t cand2 = __riscv_vmerge_vvm_f64m1(vmin_acc, cand2_val, m_i_lt_ft, vl);
                    vmin_acc = __riscv_vfmin_vv_f64m1(vmin_acc, cand2, vl);

                    j += (int)vl;
                }

                vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(minu, vlmax);
                vfloat64m1_t vred = __riscv_vfredmin_vs_f64m1_f64m1(vmin_acc, vinit, vlmax);
                minu = __riscv_vfmv_f_s_f64m1_f64(vred);
            }
        }

        res += (prev + minu) * 0.25;
    }

    return res;
}
