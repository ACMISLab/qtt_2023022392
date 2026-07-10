/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0274
 * Dataset record id: seed_293_codenet_snippet_aee445b83a4f5cec
 * sample_id: seed_293_codenet_snippet_aee445b83a4f5cec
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
float seed_fn_293_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, int n, int p) {
    if (p < 1) {
        p = 1;
    }
    float ret = 0.0f;
    for (int i = 0; i < n; ++i) {
        float dx = (float)x[i] - (float)y[i];
        float adx = dx < 0.0f ? -dx : dx;
        float term = 1.0f;
        for (int k = 0; k < p; ++k) {
            term *= adx;
        }
        ret += term;
    }
    if (ret <= 0.0f) {
        return 0.0f;
    }
    float r = ret > 1.0f ? ret : 1.0f;
    for (int it = 0; it < 8; ++it) {
        float denom = 1.0f;
        for (int k = 1; k < p; ++k) {
            denom *= r;
        }
        if (denom != 0.0f) {
            r = ((float)(p - 1) * r + ret / denom) / (float)p;
        }
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_293_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, int n, int p) {
    if (p < 1) {
        p = 1;
    }
    if (n <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t vsum = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t vx16 = __riscv_vle16_v_f16m1(x + i, vl);
        vfloat16m1_t vy16 = __riscv_vle16_v_f16m1(y + i, vl);
        vfloat32m2_t vx32 = __riscv_vfwcvt_f_f_v_f32m2(vx16, vl);
        vfloat32m2_t vy32 = __riscv_vfwcvt_f_f_v_f32m2(vy16, vl);

        vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(vx32, vy32, vl);
        vbool16_t mneg = __riscv_vmflt_vf_f32m2_b16(dx, 0.0f, vl);
        vfloat32m2_t ndx = __riscv_vfneg_v_f32m2(dx, vl);
        vfloat32m2_t adx = __riscv_vmerge_vvm_f32m2(dx, ndx, mneg, vl);

        vfloat32m2_t term = __riscv_vfmv_v_f_f32m2(1.0f, vl);
        for (int k = 0; k < p; ++k) {
            term = __riscv_vfmul_vv_f32m2(term, adx, vl);
        }
        vsum = __riscv_vfadd_vv_f32m2(vsum, term, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m2_f32m1(vsum, vzero, vlmax);
    float ret = __riscv_vfmv_f_s_f32m1_f32(red);
    if (ret <= 0.0f) {
        return 0.0f;
    }
    float r = ret > 1.0f ? ret : 1.0f;
    for (int it = 0; it < 8; ++it) {
        float denom = 1.0f;
        for (int k = 1; k < p; ++k) {
            denom *= r;
        }
        if (denom != 0.0f) {
            r = ((float)(p - 1) * r + ret / denom) / (float)p;
        }
    }
    return r;
}
