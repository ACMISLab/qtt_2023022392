/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0126
 * Dataset record id: seed_142_codenet_snippet_52402e189fe25299
 * sample_id: seed_142_codenet_snippet_52402e189fe25299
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
float seed_fn_142_codenet_snip(int n, const _Float16 *restrict p) {
    if (n <= 0) {
        return 0.0f;
    }
    float zero = 1.0f;
    for (int i = 0; i < n; ++i) {
        float pi = (float)p[i];
        zero *= 1.0f - pi;
    }
    return zero;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_142_codenet_snip(int n, const _Float16 *restrict p) {
    if (n <= 0) {
        return 0.0f;
    }
    size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);
    vfloat32m8_t vones = __riscv_vfmv_v_f_f32m8(1.0f, vlmax);
    vfloat32m8_t vacc = vones;

    const _Float16 *ptr = p;
    int remaining = n;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e16m4((size_t)remaining);
        vfloat16m4_t vph = __riscv_vle16_v_f16m4(ptr, vl);
        vfloat32m8_t vp = __riscv_vfwcvt_f_f_v_f32m8(vph, vl);
        vfloat32m8_t vq = __riscv_vfsub_vv_f32m8(vones, vp, vl);
        vacc = __riscv_vfmul_vv_f32m8(vacc, vq, vl);
        ptr += vl;
        remaining -= (int)vl;
    }

    size_t vlred = vlmax;
    vfloat32m8_t vprod = vacc;
    while (vlred > 1) {
        size_t half = vlred >> 1;
        vfloat32m8_t vshift = __riscv_vslidedown_vx_f32m8(vprod, half, vlred);
        vprod = __riscv_vfmul_vv_f32m8(vprod, vshift, half);
        vlred = half;
    }

    float out;
    __riscv_vse32_v_f32m8(&out, vprod, 1);
    return out;
}
