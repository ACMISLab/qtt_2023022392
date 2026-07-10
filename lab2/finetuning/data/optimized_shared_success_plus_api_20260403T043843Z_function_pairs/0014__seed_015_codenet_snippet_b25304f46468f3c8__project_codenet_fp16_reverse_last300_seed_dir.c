/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0014
 * Dataset record id: seed_015_codenet_snippet_b25304f46468f3c8
 * sample_id: seed_015_codenet_snippet_b25304f46468f3c8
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
void seed_fn_015_codenet_snip(const _Float16 *restrict a, int n, int k, float *restrict pref, float *restrict pos_pref, float *restrict pos_post, float *restrict out)
{
    if (k < 1) {
        k = 1;
    }
    if (k > n) {
        k = n;
    }
    pref[0] = 0.0f;
    pos_pref[0] = 0.0f;
    for (int i = 0; i < n; ++i) {
        float x = (float)a[i];
        pref[i + 1] = pref[i] + x;
        pos_pref[i + 1] = pos_pref[i] + (x > 0.0f ? x : 0.0f);
    }
    pos_post[n] = 0.0f;
    for (int i = n - 1; i >= 0; --i) {
        float x = (float)a[i];
        pos_post[i] = pos_post[i + 1] + (x > 0.0f ? x : 0.0f);
    }
    float ans = 0.0f;
    for (int i = 0; i + k <= n; ++i) {
        float mid = pref[i + k] - pref[i];
        if (mid < 0.0f) {
            mid = 0.0f;
        }
        float cand = pos_pref[i] + mid + pos_post[i + k];
        if (cand > ans) {
            ans = cand;
        }
    }
    out[0] = ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_015_codenet_snip(const _Float16 *restrict a, int n, int k, float *restrict pref, float *restrict pos_pref, float *restrict pos_post, float *restrict out)
{
    if (k < 1) {
        k = 1;
    }
    if (k > n) {
        k = n;
    }
    pref[0] = 0.0f;
    pos_pref[0] = 0.0f;

    float pref_base = 0.0f;
    float pos_base = 0.0f;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t a16 = __riscv_vle16_v_f16m1(&a[i], vl);
        vfloat32m2_t x = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);

        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vbool16_t pos_mask = __riscv_vmfgt_vf_f32m2_b16(x, 0.0f, vl);
        vfloat32m2_t pos_x = __riscv_vmerge_vvm_f32m2(zero, x, pos_mask, vl);

        vfloat32m2_t scan_pref = x;
        vfloat32m2_t scan_pos = pos_x;
        for (size_t step = 1; step < vl; step <<= 1) {
            vfloat32m2_t sp = __riscv_vslideup_vx_f32m2(zero, scan_pref, step, vl);
            scan_pref = __riscv_vfadd_vv_f32m2(scan_pref, sp, vl);
            vfloat32m2_t spp = __riscv_vslideup_vx_f32m2(zero, scan_pos, step, vl);
            scan_pos = __riscv_vfadd_vv_f32m2(scan_pos, spp, vl);
        }

        vfloat32m2_t base_pref = __riscv_vfmv_v_f_f32m2(pref_base, vl);
        vfloat32m2_t base_pos = __riscv_vfmv_v_f_f32m2(pos_base, vl);

        vfloat32m2_t out_pref = __riscv_vfadd_vv_f32m2(scan_pref, base_pref, vl);
        vfloat32m2_t out_pos = __riscv_vfadd_vv_f32m2(scan_pos, base_pos, vl);

        __riscv_vse32_v_f32m2(&pref[i + 1], out_pref, vl);
        __riscv_vse32_v_f32m2(&pos_pref[i + 1], out_pos, vl);

        vfloat32m2_t last_pref = __riscv_vslidedown_vx_f32m2(out_pref, vl - 1, vl);
        vfloat32m2_t last_pos = __riscv_vslidedown_vx_f32m2(out_pos, vl - 1, vl);
        pref_base = __riscv_vfmv_f_s_f32m2_f32(last_pref);
        pos_base = __riscv_vfmv_f_s_f32m2_f32(last_pos);

        i += (int)vl;
    }

    pos_post[n] = 0.0f;
    float suffix_base = 0.0f;
    i = n;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)i);
        i -= (int)vl;

        vfloat16m1_t a16 = __riscv_vle16_v_f16m1(&a[i], vl);
        vfloat32m2_t x = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);

        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vbool16_t pos_mask = __riscv_vmfgt_vf_f32m2_b16(x, 0.0f, vl);
        vfloat32m2_t pos_x = __riscv_vmerge_vvm_f32m2(zero, x, pos_mask, vl);

        vfloat32m2_t scan = pos_x;
        for (size_t step = 1; step < vl; step <<= 1) {
            vfloat32m2_t shifted = __riscv_vslidedown_vx_f32m2(scan, step, vl);
            scan = __riscv_vfadd_vv_f32m2(scan, shifted, vl);
        }

        vfloat32m2_t base = __riscv_vfmv_v_f_f32m2(suffix_base, vl);
        vfloat32m2_t outv = __riscv_vfadd_vv_f32m2(scan, base, vl);
        __riscv_vse32_v_f32m2(&pos_post[i], outv, vl);

        suffix_base = __riscv_vfmv_f_s_f32m2_f32(outv);
    }

    int m = n - k + 1;
    size_t vlmax = __riscv_vsetvl_e32m2((size_t)m);
    vfloat32m2_t v_ans = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    int j = 0;
    while (j < m) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(m - j));

        vfloat32m2_t pref_i = __riscv_vle32_v_f32m2(&pref[j], vl);
        vfloat32m2_t pref_ik = __riscv_vle32_v_f32m2(&pref[j + k], vl);
        vfloat32m2_t mid = __riscv_vfsub_vv_f32m2(pref_ik, pref_i, vl);

        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vbool16_t neg_mask = __riscv_vmflt_vf_f32m2_b16(mid, 0.0f, vl);
        mid = __riscv_vmerge_vvm_f32m2(mid, zero, neg_mask, vl);

        vfloat32m2_t cand = __riscv_vfadd_vv_f32m2(__riscv_vle32_v_f32m2(&pos_pref[j], vl), mid, vl);
        cand = __riscv_vfadd_vv_f32m2(cand, __riscv_vle32_v_f32m2(&pos_post[j + k], vl), vl);

        vbool16_t better = __riscv_vmfgt_vv_f32m2_b16(cand, v_ans, vl);
        v_ans = __riscv_vmerge_vvm_f32m2(v_ans, cand, better, vl);

        j += (int)vl;
    }

    vfloat32m1_t init = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t red = __riscv_vfredmax_vs_f32m2_f32m1(v_ans, init, vlmax);
    out[0] = __riscv_vfmv_f_s_f32m1_f32(red);
}
