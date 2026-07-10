/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0040
 * Dataset record id: seed_049_codenet_snippet_8b3395765b5311be
 * sample_id: seed_049_codenet_snippet_8b3395765b5311be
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
float seed_fn_049_codenet_snip(
    int T2,
    int n,
    const float *restrict ft,
    const float *restrict tt,
    const float *restrict v,
    const _Float16 *restrict tweak
) {
    float prev = 0.0f;
    float res = 0.0f;
    for (int step = 1; step <= T2; step++) {
        float t = 0.5f * (float)step;
        float best = 100.0f;
        for (int j = 0; j <= n + 1; j++) {
            float cand = v[j] + 0.25f * (float)tweak[j];
            if (j >= 1 && t < ft[j]) {
                cand += ft[j] - t;
            } else if (t > tt[j]) {
                cand += t - tt[j];
            }
            if (cand < best) {
                best = cand;
            }
        }
        res += 0.25f * (prev + best);
        prev = best;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_049_codenet_snip(
    int T2,
    int n,
    const float *restrict ft,
    const float *restrict tt,
    const float *restrict v,
    const _Float16 *restrict tweak
) {
    float prev = 0.0f;
    float res = 0.0f;

    int inner_count = n + 1; // vectorized j = 1..n+1

    for (int step = 1; step <= T2; step++) {
        float t = 0.5f * (float)step;
        float best = 100.0f;

        float cand0 = v[0] + 0.25f * (float)tweak[0];
        if (t > tt[0]) {
            cand0 += t - tt[0];
        }
        if (cand0 < best) {
            best = cand0;
        }

        if (inner_count > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_count);
            vfloat32m1_t vbest = __riscv_vfmv_v_f_f32m1(100.0f, vlmax);
            vfloat32m1_t vt = __riscv_vfmv_v_f_f32m1(t, vlmax);

            int j = 0;
            while (j < inner_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_count - j));
                int idx = 1 + j;

                vfloat32m1_t vv = __riscv_vle32_v_f32m1(&v[idx], vl);
                vfloat16mf2_t vtweak_h = __riscv_vle16_v_f16mf2(&tweak[idx], vl);
                vfloat32m1_t vtweak = __riscv_vfwcvt_f_f_v_f32m1(vtweak_h, vl);
                vfloat32m1_t vcand =
                    __riscv_vfadd_vv_f32m1(vv, __riscv_vfmul_vf_f32m1(vtweak, 0.25f, vl), vl);

                vfloat32m1_t vft = __riscv_vle32_v_f32m1(&ft[idx], vl);
                vfloat32m1_t vtt = __riscv_vle32_v_f32m1(&tt[idx], vl);

                vbool32_t m_lt = __riscv_vmflt_vv_f32m1_b32(vt, vft, vl);
                vbool32_t m_gt = __riscv_vmfgt_vv_f32m1_b32(vt, vtt, vl);
                vbool32_t m_gt_only =
                    __riscv_vmand_mm_b32(m_gt, __riscv_vmnot_m_b32(m_lt, vl), vl);

                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t vdist = __riscv_vmerge_vvm_f32m1(
                    vzero, __riscv_vfsub_vv_f32m1(vft, vt, vl), m_lt, vl);
                vdist = __riscv_vmerge_vvm_f32m1(
                    vdist, __riscv_vfsub_vv_f32m1(vt, vtt, vl), m_gt_only, vl);

                vcand = __riscv_vfadd_vv_f32m1(vcand, vdist, vl);
                vbest = __riscv_vfmin_vv_f32m1(vbest, vcand, vl);

                j += (int)vl;
            }

            vfloat32m1_t vred = __riscv_vfredmin_vs_f32m1_f32m1(
                vbest, __riscv_vfmv_v_f_f32m1(100.0f, vlmax), vlmax);
            float best_vec = __riscv_vfmv_f_s_f32m1_f32(vred);
            if (best_vec < best) {
                best = best_vec;
            }
        }

        res += 0.25f * (prev + best);
        prev = best;
    }
    return res;
}
