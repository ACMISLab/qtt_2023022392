/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0010
 * Dataset record id: seed_011_codenet_snippet_2f96919cfd7862b4
 * sample_id: seed_011_codenet_snippet_2f96919cfd7862b4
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
void seed_fn_011_codenet_snip(const _Float16 *restrict s_in, const _Float16 *restrict op_in, int n, float *restrict ss, float *restrict ab)
{
    ss[0] = 0.0f;
    for (int i = 1; i <= n; ++i) {
        float si = (float)s_in[i - 1];
        float oi = (float)op_in[i - 1];
        float sign = oi < 0.0f ? -1.0f : 1.0f;
        ss[i] = ss[i - 1] + sign * si;
    }
    ab[n] = 0.0f;
    for (int i = n - 1; i >= 0; --i) {
        float si = (float)s_in[i];
        float oi = (float)op_in[i];
        float sign = oi < 0.0f ? -1.0f : 1.0f;
        ab[i] = ab[i + 1] + sign * si;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_011_codenet_snip(const _Float16 *restrict s_in, const _Float16 *restrict op_in, int n, float *restrict ss, float *restrict ab)
{
    ss[0] = 0.0f;
    float prefix = 0.0f;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t s16 = __riscv_vle16_v_f16m1(&s_in[i], vl);
        vfloat16m1_t o16 = __riscv_vle16_v_f16m1(&op_in[i], vl);

        vfloat32m2_t s32 = __riscv_vfwcvt_f_f_v_f32m2(s16, vl);
        vfloat32m2_t o32 = __riscv_vfwcvt_f_f_v_f32m2(o16, vl);

        vbool16_t neg_mask = __riscv_vmflt_vf_f32m2_b16(o32, 0.0f, vl);
        vfloat32m2_t neg_s32 = __riscv_vfneg_v_f32m2(s32, vl);
        vfloat32m2_t a = __riscv_vmerge_vvm_f32m2(s32, neg_s32, neg_mask, vl);

        vfloat32m2_t scan = a;
        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (size_t step = 1; step < vl; step <<= 1) {
            vfloat32m2_t shifted = __riscv_vslideup_vx_f32m2(zero, scan, step, vl);
            scan = __riscv_vfadd_vv_f32m2(scan, shifted, vl);
        }

        vfloat32m2_t base = __riscv_vfmv_v_f_f32m2(prefix, vl);
        vfloat32m2_t out = __riscv_vfadd_vv_f32m2(scan, base, vl);
        __riscv_vse32_v_f32m2(&ss[i + 1], out, vl);

        vfloat32m2_t last = __riscv_vslidedown_vx_f32m2(out, vl - 1, vl);
        prefix = __riscv_vfmv_f_s_f32m2_f32(last);
        i += (int)vl;
    }

    ab[n] = 0.0f;
    float suffix = 0.0f;
    i = n;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)i);
        i -= (int)vl;

        vfloat16m1_t s16 = __riscv_vle16_v_f16m1(&s_in[i], vl);
        vfloat16m1_t o16 = __riscv_vle16_v_f16m1(&op_in[i], vl);

        vfloat32m2_t s32 = __riscv_vfwcvt_f_f_v_f32m2(s16, vl);
        vfloat32m2_t o32 = __riscv_vfwcvt_f_f_v_f32m2(o16, vl);

        vbool16_t neg_mask = __riscv_vmflt_vf_f32m2_b16(o32, 0.0f, vl);
        vfloat32m2_t neg_s32 = __riscv_vfneg_v_f32m2(s32, vl);
        vfloat32m2_t a = __riscv_vmerge_vvm_f32m2(s32, neg_s32, neg_mask, vl);

        vfloat32m2_t scan = a;
        for (size_t step = 1; step < vl; step <<= 1) {
            vfloat32m2_t shifted = __riscv_vslidedown_vx_f32m2(scan, step, vl);
            scan = __riscv_vfadd_vv_f32m2(scan, shifted, vl);
        }

        vfloat32m2_t base = __riscv_vfmv_v_f_f32m2(suffix, vl);
        vfloat32m2_t out = __riscv_vfadd_vv_f32m2(scan, base, vl);
        __riscv_vse32_v_f32m2(&ab[i], out, vl);

        suffix = __riscv_vfmv_f_s_f32m2_f32(out);
    }
}
