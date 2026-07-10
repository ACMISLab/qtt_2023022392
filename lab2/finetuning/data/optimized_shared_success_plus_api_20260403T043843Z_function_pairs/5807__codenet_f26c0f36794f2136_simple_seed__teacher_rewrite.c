/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5807
 * Dataset record id: teacher::codenet_f26c0f36794f2136_simple_seed::grounded_direct_v1
 * sample_id: codenet_f26c0f36794f2136_simple_seed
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
double f(const double *a, double *out, int n){
    double ret = 0.0;
    double best = 0.0;
    for(int i = 0; i < n; ++i){
        double v = a[i];
        double av = (v < 0.0) ? -v : v;
        double feat = v / (av + 1.0);
        out[i] = feat;
        if(i == 0 || feat < best){
            best = feat;
            ret = v;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double f(const double *a, double *out, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    double v0 = a[0];
    double av0 = (v0 < 0.0) ? -v0 : v0;
    double feat0 = v0 / (av0 + 1.0);
    out[0] = feat0;

    double best = feat0;
    double ret = v0;

    int i = 1;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t av = __riscv_vfsgnjx_vv_f64m1(v, v, vl);
        vfloat64m1_t denom = __riscv_vfadd_vf_f64m1(av, 1.0, vl);
        vfloat64m1_t feat = __riscv_vfdiv_vv_f64m1(v, denom, vl);
        __riscv_vse64_v_f64m1(out + i, feat, vl);

        if (best == best) {
            vfloat64m1_t vbest = __riscv_vfmv_v_f_f64m1(best, vl);
            vbool64_t m_ord = __riscv_vmfeq_vv_f64m1_b64(feat, feat, vl);
            vfloat64m1_t vclean = __riscv_vmerge_vvm_f64m1(vbest, feat, m_ord, vl);

            vfloat64m1_t vminv = __riscv_vfredmin_vs_f64m1_f64m1(vclean, vbest, vl);
            double cand = __riscv_vfmv_f_s_f64m1_f64(vminv);

            if (cand < best) {
                vbool64_t m_eq = __riscv_vmfeq_vf_f64m1_b64(feat, cand, vl);
                long lane = __riscv_vfirst_m_b64(m_eq, vl);
                if (lane >= 0) {
                    vfloat64m1_t vsel = __riscv_vslidedown_vx_f64m1(v, (size_t)lane, vl);
                    ret = __riscv_vfmv_f_s_f64m1_f64(vsel);
                    best = cand;
                }
            }
        }

        i += (int)vl;
    }

    return ret;
}
