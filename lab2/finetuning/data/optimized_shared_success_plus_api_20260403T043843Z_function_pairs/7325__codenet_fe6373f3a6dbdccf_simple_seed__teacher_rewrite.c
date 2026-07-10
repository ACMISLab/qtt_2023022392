/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7325
 * Dataset record id: teacher::codenet_fe6373f3a6dbdccf_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe6373f3a6dbdccf_simple_seed
 * split: test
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
double simple_seed(double time, double vel, const double *l, const double *r, const double *cv, int m)
{
    double v = 10000.0;
    for (int i = 0; i < m; ++i)
    {
        double cand = cv[i];
        if (time <= l[i])
        {
            cand += (l[i] - time);
        }
        else if (time >= r[i])
        {
            cand += (time - r[i]);
        }
        if (cand < v)
        {
            v = cand;
        }
    }
    return (vel + v) * 0.25;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(double time, double vel, const double *l, const double *r, const double *cv, int m)
{
    const double v0 = 10000.0;
    size_t vl = __riscv_vsetvlmax_e64m1();

    vfloat64m1_t vbest = __riscv_vfmv_v_f_f64m1(v0, vl);
    vfloat64m1_t vinf = __riscv_vfmv_v_f_f64m1(__builtin_huge_val(), vl);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);

    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    for (int i = 0; i < m; i += (int)vl) {
        uint64_t rem = (uint64_t)(m - i);
        vbool64_t m_active = __riscv_vmsltu_vx_u64m1_b64(vid, rem, vl);

        vfloat64m1_t vcv = __riscv_vle64_v_f64m1_m(m_active, cv + i, vl);
        vfloat64m1_t vlv = __riscv_vle64_v_f64m1_m(m_active, l + i, vl);
        vfloat64m1_t vrv = __riscv_vle64_v_f64m1_m(m_active, r + i, vl);

        vbool64_t m_left = __riscv_vmfge_vf_f64m1_b64(vlv, time, vl);
        vbool64_t m_right = __riscv_vmfle_vf_f64m1_b64(vrv, time, vl);

        vfloat64m1_t vtime = __riscv_vfmv_v_f_f64m1(time, vl);
        vfloat64m1_t v_dist = vzero;
        v_dist = __riscv_vmerge_vvm_f64m1(v_dist, __riscv_vfsub_vv_f64m1(vtime, vrv, vl), m_right, vl);
        v_dist = __riscv_vmerge_vvm_f64m1(v_dist, __riscv_vfsub_vf_f64m1(vlv, time, vl), m_left, vl);

        vfloat64m1_t v_cand = __riscv_vfadd_vv_f64m1(vcv, v_dist, vl);
        v_cand = __riscv_vmerge_vvm_f64m1(vinf, v_cand, m_active, vl);

        vbest = __riscv_vfmin_vv_f64m1(vbest, v_cand, vl);
    }

    vfloat64m1_t v_acc = __riscv_vfmv_v_f_f64m1(v0, vl);
    vfloat64m1_t v_min = __riscv_vfredmin_vs_f64m1_f64m1(vbest, v_acc, vl);
    double v = __riscv_vfmv_f_s_f64m1_f64(v_min);
    return (vel + v) * 0.25;
}
