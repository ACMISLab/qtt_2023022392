/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1264
 * Dataset record id: teacher::codenet_2d360b61df7747f1_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d360b61df7747f1_simple_seed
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
double rvv_seed_simple_fp(const double *restrict t, const double *restrict v, int N)
{
    const double tN = t[N];
    double ans = 0.0;

    for (double i = 0.0; i < tN; i += 0.5) {
        double l = (i < (tN - i)) ? i : (tN - i);
        double r = ((i + 0.5) < (tN - 0.5 - i)) ? (i + 0.5) : (tN - 0.5 - i);

        for (int j = 0; j < N; ++j) {
            const double tj = t[j];
            const double tj1 = t[j + 1];
            const double vj = v[j];

            const int cond1 = (i + 0.5 <= tj);
            const int cond2 = (i >= tj1);

            const double cand_l = cond1 ? (vj + (tj - i)) : (cond2 ? (vj + (i - tj1)) : vj);
            const double cand_r = cond1 ? (vj + (tj - 0.5 - i)) : (cond2 ? (vj + (i + 0.5 - tj1)) : vj);

            l = (cand_l < l) ? cand_l : l;
            r = (cand_r < r) ? cand_r : r;
        }

        ans += (l + r) * 0.25;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_simple_fp(const double *restrict t, const double *restrict v, int N)
{
    const double tN = t[N];
    double ans = 0.0;

    for (double i = 0.0; i < tN; i += 0.5) {
        const double ip = i + 0.5;
        double l = (i < (tN - i)) ? i : (tN - i);
        double r = (ip < (tN - 0.5 - i)) ? ip : (tN - 0.5 - i);

        if (N > 0) {
            size_t vlmax = __riscv_vsetvl_e64m1((size_t)N);
            vfloat64m1_t vmin_l = __riscv_vfmv_v_f_f64m1(l, vlmax);
            vfloat64m1_t vmin_r = __riscv_vfmv_v_f_f64m1(r, vlmax);

            for (int j = 0; j < N; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(N - j));

                vfloat64m1_t vtj = __riscv_vle64_v_f64m1(t + j, vl);
                vfloat64m1_t vtj1 = __riscv_vle64_v_f64m1(t + j + 1, vl);
                vfloat64m1_t vvj = __riscv_vle64_v_f64m1(v + j, vl);

                vbool64_t m_cond1 = __riscv_vmfge_vf_f64m1_b64(vtj, ip, vl);
                vbool64_t m_cond2 = __riscv_vmfle_vf_f64m1_b64(vtj1, i, vl);

                vfloat64m1_t cand_l1 =
                    __riscv_vfadd_vv_f64m1(vvj, __riscv_vfsub_vf_f64m1(vtj, i, vl), vl);
                vfloat64m1_t cand_l2 =
                    __riscv_vfadd_vv_f64m1(vvj, __riscv_vfrsub_vf_f64m1(vtj1, i, vl), vl);
                vfloat64m1_t cand_l = __riscv_vmerge_vvm_f64m1(vvj, cand_l2, m_cond2, vl);
                cand_l = __riscv_vmerge_vvm_f64m1(cand_l, cand_l1, m_cond1, vl);

                vbool64_t m_lt_l = __riscv_vmflt_vv_f64m1_b64(cand_l, vmin_l, vl);
                vmin_l = __riscv_vmerge_vvm_f64m1(vmin_l, cand_l, m_lt_l, vl);

                vfloat64m1_t cand_r1 =
                    __riscv_vfadd_vv_f64m1(vvj, __riscv_vfsub_vf_f64m1(vtj, ip, vl), vl);
                vfloat64m1_t cand_r2 =
                    __riscv_vfadd_vv_f64m1(vvj, __riscv_vfrsub_vf_f64m1(vtj1, ip, vl), vl);
                vfloat64m1_t cand_r = __riscv_vmerge_vvm_f64m1(vvj, cand_r2, m_cond2, vl);
                cand_r = __riscv_vmerge_vvm_f64m1(cand_r, cand_r1, m_cond1, vl);

                vbool64_t m_lt_r = __riscv_vmflt_vv_f64m1_b64(cand_r, vmin_r, vl);
                vmin_r = __riscv_vmerge_vvm_f64m1(vmin_r, cand_r, m_lt_r, vl);

                j += (int)vl;
            }

            double tmp[1];
            vfloat64m1_t vinit_l = __riscv_vfmv_v_f_f64m1(l, vlmax);
            vfloat64m1_t vred_l = __riscv_vfredmin_vs_f64m1_f64m1(vmin_l, vinit_l, vlmax);
            __riscv_vse64_v_f64m1(tmp, vred_l, 1);
            l = tmp[0];

            vfloat64m1_t vinit_r = __riscv_vfmv_v_f_f64m1(r, vlmax);
            vfloat64m1_t vred_r = __riscv_vfredmin_vs_f64m1_f64m1(vmin_r, vinit_r, vlmax);
            __riscv_vse64_v_f64m1(tmp, vred_r, 1);
            r = tmp[0];
        }

        ans += (l + r) * 0.25;
    }

    return ans;
}
