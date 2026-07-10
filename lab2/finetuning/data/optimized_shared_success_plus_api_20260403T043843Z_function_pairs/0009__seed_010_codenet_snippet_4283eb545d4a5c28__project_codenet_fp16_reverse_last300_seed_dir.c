/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0009
 * Dataset record id: seed_010_codenet_snippet_4283eb545d4a5c28
 * sample_id: seed_010_codenet_snippet_4283eb545d4a5c28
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
float seed_fn_010_codenet_snip(
    const _Float16 *restrict s,
    const _Float16 *restrict op,
    int n,
    float *restrict prefix,
    float *restrict tail,
    float *restrict best_after)
{
    prefix[0] = 0.0f;
    for (int i = 0; i < n; ++i) {
        float si = (float)s[i];
        float sign = (float)op[i] < 0.0f ? -1.0f : 1.0f;
        prefix[i + 1] = prefix[i] + sign * si;
    }

    tail[n] = 0.0f;
    best_after[n] = prefix[n];
    for (int i = n - 1; i >= 0; --i) {
        float si = (float)s[i];
        float signed_si = (float)op[i] < 0.0f ? -si : si;
        float skip_here = prefix[i] + tail[i + 1];

        tail[i] = tail[i + 1] + si;
        best_after[i] = best_after[i + 1] < skip_here ? best_after[i + 1] : skip_here;
        if (signed_si < 0.0f && prefix[i] < best_after[i]) {
            best_after[i] = prefix[i];
        }
    }
    return best_after[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_010_codenet_snip(
    const _Float16 *restrict s,
    const _Float16 *restrict op,
    int n,
    float *restrict prefix,
    float *restrict tail,
    float *restrict best_after)
{
    if (n <= 0) {
        if (n == 0) {
            prefix[0] = 0.0f;
            tail[0] = 0.0f;
            best_after[0] = 0.0f;
        }
        return 0.0f;
    }

    prefix[0] = 0.0f;
    float pref = 0.0f;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t s16 = __riscv_vle16_v_f16m1(&s[i], vl);
        vfloat16m1_t o16 = __riscv_vle16_v_f16m1(&op[i], vl);
        vfloat32m2_t s32 = __riscv_vfwcvt_f_f_v_f32m2(s16, vl);
        vfloat32m2_t o32 = __riscv_vfwcvt_f_f_v_f32m2(o16, vl);

        vbool16_t neg_mask = __riscv_vmflt_vf_f32m2_b16(o32, 0.0f, vl);
        vfloat32m2_t neg_s32 = __riscv_vfneg_v_f32m2(s32, vl);
        vfloat32m2_t signed_v = __riscv_vmerge_vvm_f32m2(s32, neg_s32, neg_mask, vl);

        vfloat32m2_t scan = signed_v;
        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (size_t step = 1; step < vl; step <<= 1) {
            vfloat32m2_t shifted = __riscv_vslideup_vx_f32m2(zero, scan, step, vl);
            scan = __riscv_vfadd_vv_f32m2(scan, shifted, vl);
        }

        vfloat32m2_t base = __riscv_vfmv_v_f_f32m2(pref, vl);
        vfloat32m2_t out = __riscv_vfadd_vv_f32m2(scan, base, vl);
        __riscv_vse32_v_f32m2(&prefix[i + 1], out, vl);

        vfloat32m2_t last = __riscv_vslidedown_vx_f32m2(out, vl - 1, vl);
        pref = __riscv_vfmv_f_s_f32m2_f32(last);

        i += (int)vl;
    }

    tail[n] = 0.0f;
    float suf = 0.0f;
    i = n;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)i);
        i -= (int)vl;

        vfloat16m1_t s16 = __riscv_vle16_v_f16m1(&s[i], vl);
        vfloat32m2_t s32 = __riscv_vfwcvt_f_f_v_f32m2(s16, vl);

        vfloat32m2_t scan = s32;
        for (size_t step = 1; step < vl; step <<= 1) {
            vfloat32m2_t shifted = __riscv_vslidedown_vx_f32m2(scan, step, vl);
            scan = __riscv_vfadd_vv_f32m2(scan, shifted, vl);
        }

        vfloat32m2_t base = __riscv_vfmv_v_f_f32m2(suf, vl);
        vfloat32m2_t out = __riscv_vfadd_vv_f32m2(scan, base, vl);
        __riscv_vse32_v_f32m2(&tail[i], out, vl);
        suf = __riscv_vfmv_f_s_f32m2_f32(out);
    }

    best_after[n] = prefix[n];
    for (int k = n - 1; k >= 0; --k) {
        float si = (float)s[k];
        float signed_si = (float)op[k] < 0.0f ? -si : si;
        float skip_here = prefix[k] + tail[k + 1];

        float best = best_after[k + 1] < skip_here ? best_after[k + 1] : skip_here;
        if (signed_si < 0.0f && prefix[k] < best) {
            best = prefix[k];
        }
        best_after[k] = best;
    }

    return best_after[0];
}
