/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0048
 * Dataset record id: seed_057_codenet_snippet_eade11b3d8509812
 * sample_id: seed_057_codenet_snippet_eade11b3d8509812
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
float seed_fn_057_codenet_snip(float a, int n, const _Float16 *restrict l, const _Float16 *restrict r, const _Float16 *restrict v) {
    float minimum = 100000.0f;
    for (int i = 0; i < n; i++) {
        float li = (float)l[i];
        float ri = (float)r[i];
        float vi = (float)v[i];
        float cand;
        if (a >= ri) {
            cand = a - ri + vi;
        } else if (a <= li) {
            cand = li - a + vi;
        } else {
            cand = vi;
        }
        if (cand < minimum) {
            minimum = cand;
        }
    }
    return minimum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_057_codenet_snip(float a, int n, const _Float16 *restrict l, const _Float16 *restrict r, const _Float16 *restrict v) {
    float minimum = 100000.0f;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvlmax_e16m4();
        vfloat32m8_t vmin = __riscv_vfmv_v_f_f32m8(minimum, vlmax);
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e16m4((size_t)(n - i));
            vfloat16m4_t vl16 = __riscv_vle16_v_f16m4(l + i, vl);
            vfloat16m4_t vr16 = __riscv_vle16_v_f16m4(r + i, vl);
            vfloat16m4_t vv16 = __riscv_vle16_v_f16m4(v + i, vl);

            vfloat32m8_t l32 = __riscv_vfwcvt_f_f_v_f32m8(vl16, vl);
            vfloat32m8_t r32 = __riscv_vfwcvt_f_f_v_f32m8(vr16, vl);
            vfloat32m8_t v32 = __riscv_vfwcvt_f_f_v_f32m8(vv16, vl);

            vfloat32m8_t cand = v32;

            vbool4_t m_a_ge_r = __riscv_vmfle_vf_f32m8_b4(r32, a, vl);
            vfloat32m8_t diff1 = __riscv_vfrsub_vf_f32m8(r32, a, vl);
            cand = __riscv_vfadd_vv_f32m8_m(m_a_ge_r, cand, diff1, vl);

            vbool4_t m_a_le_l = __riscv_vmfge_vf_f32m8_b4(l32, a, vl);
            vbool4_t m_not_ge = __riscv_vmnot_m_b4(m_a_ge_r, vl);
            vbool4_t m_case2 = __riscv_vmand_mm_b4(m_a_le_l, m_not_ge, vl);
            vfloat32m8_t diff2 = __riscv_vfsub_vf_f32m8(l32, a, vl);
            cand = __riscv_vfadd_vv_f32m8_m(m_case2, cand, diff2, vl);

            vmin = __riscv_vfmin_vv_f32m8(vmin, cand, vl);
            i += (int)vl;
        }
        vfloat32m1_t vinit = __riscv_vfmv_s_f_f32m1(minimum, 1);
        vfloat32m1_t vres = __riscv_vfredmin_vs_f32m8_f32m1(vmin, vinit, vlmax);
        minimum = __riscv_vfmv_f_s_f32m1_f32(vres);
    }
    return minimum;
}
