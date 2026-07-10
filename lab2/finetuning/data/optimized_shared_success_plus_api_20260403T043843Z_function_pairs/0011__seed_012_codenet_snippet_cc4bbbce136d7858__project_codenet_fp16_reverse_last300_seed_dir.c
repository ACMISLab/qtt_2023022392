/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0011
 * Dataset record id: seed_012_codenet_snippet_cc4bbbce136d7858
 * sample_id: seed_012_codenet_snippet_cc4bbbce136d7858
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
void seed_fn_012_codenet_snip(const _Float16 *restrict in_vals, const _Float16 *restrict in_ops, int n, float *restrict s, float *restrict ss)
{
    s[0] = 0.0f;
    ss[0] = 0.0f;
    for (int i = 1; i <= n; ++i) {
        float v = (float)in_vals[i - 1];
        s[i] = v;
    }
    for (int i = 1; i <= n; ++i) {
        float opv = i == 1 ? 1.0f : (float)in_ops[i - 1];
        float sign = opv < 0.0f ? -1.0f : 1.0f;
        ss[i] = ss[i - 1] + sign * s[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_012_codenet_snip(const _Float16 *restrict in_vals, const _Float16 *restrict in_ops, int n, float *restrict s, float *restrict ss)
{
    s[0] = 0.0f;
    ss[0] = 0.0f;

    if (n <= 0) {
        return;
    }

    float first = (float)in_vals[0];
    s[1] = first;
    ss[1] = first;

    float prefix = first;
    int i = 1;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t v16 = __riscv_vle16_v_f16m1(&in_vals[i], vl);
        vfloat16m1_t o16 = __riscv_vle16_v_f16m1(&in_ops[i], vl);

        vfloat32m2_t v32 = __riscv_vfwcvt_f_f_v_f32m2(v16, vl);
        vfloat32m2_t o32 = __riscv_vfwcvt_f_f_v_f32m2(o16, vl);

        __riscv_vse32_v_f32m2(&s[i + 1], v32, vl);

        vbool16_t neg_mask = __riscv_vmflt_vf_f32m2_b16(o32, 0.0f, vl);
        vfloat32m2_t neg_v32 = __riscv_vfneg_v_f32m2(v32, vl);
        vfloat32m2_t signed_v = __riscv_vmerge_vvm_f32m2(v32, neg_v32, neg_mask, vl);

        vfloat32m2_t scan = signed_v;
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
}
