/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7049
 * Dataset record id: teacher::codenet_b9023f3b57fa98e4_simple_seed::grounded_direct_v1
 * sample_id: codenet_b9023f3b57fa98e4_simple_seed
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
long long select_min_first_by_score_f32(const long long *restrict first, const float *restrict score, int n) {
    long long m = 0;
    float ms = 0.0f;

    if (n > 0) {
        m = first[0];
        ms = score[0];

        for (int i = 1; i < n; ++i) {
            float s = score[i];
            int take = (s < ms);
            ms = take ? s : ms;
            m = take ? first[i] : m;
        }
    }

    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long select_min_first_by_score_f32(const long long *restrict first, const float *restrict score, int n)
{
    long long m = 0;
    float ms = 0.0f;

    if (n > 0) {
        m = first[0];
        ms = score[0];

        if (ms != ms) {
            return m;
        }

        const float inf = __builtin_inff();
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t vmin = __riscv_vfmv_v_f_f32m1(ms, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vs = __riscv_vle32_v_f32m1(score + i, vl);
            vbool32_t m_nan = __riscv_vmfne_vv_f32m1_b32(vs, vs, vl);
            vfloat32m1_t vclean = __riscv_vfmerge_vfm_f32m1(vs, inf, m_nan, vl);
            vmin = __riscv_vfmin_vv_f32m1(vmin, vclean, vl);
            i += (int)vl;
        }

        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(inf, vlmax);
        vfloat32m1_t vred = __riscv_vfredmin_vs_f32m1_f32m1(vmin, vacc, vlmax);
        float minv = __riscv_vfmv_f_s_f32m1_f32(vred);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vs = __riscv_vle32_v_f32m1(score + i, vl);
            vfloat32m1_t vref = __riscv_vfmv_v_f_f32m1(minv, vl);
            vbool32_t meq = __riscv_vmfeq_vv_f32m1_b32(vs, vref, vl);
            long idx = __riscv_vfirst_m_b32(meq, vl);
            if (idx >= 0) {
                m = first[i + (int)idx];
                break;
            }
            i += (int)vl;
        }
    }

    return m;
}
