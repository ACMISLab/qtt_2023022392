/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0239
 * Dataset record id: seed_257_codenet_snippet_d7c427c486a6f917
 * sample_id: seed_257_codenet_snippet_d7c427c486a6f917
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
float seed_fn_257_codenet_snip(const _Float16 *restrict a, float *restrict pref, float *restrict post, int n) {
    if (n <= 0) {
        return 0.0f;
    }
    pref[0] = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ai = (float)a[i];
        pref[i + 1] = pref[i] + ai;
    }
    post[n] = 0.0f;
    for (int i = n - 1; i >= 0; --i) {
        float ai = (float)a[i];
        post[i] = post[i + 1] + ai;
    }
    float ans = pref[n];
    for (int i = 0; i < n; ++i) {
        float d = pref[i + 1] - post[i + 1];
        float ad = (d < 0.0f) ? -d : d;
        if (ad < ans) {
            ans = ad;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_257_codenet_snip(const _Float16 *restrict a, float *restrict pref, float *restrict post, int n) {
    if (n <= 0) {
        return 0.0f;
    }
    pref[0] = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ai = (float)a[i];
        pref[i + 1] = pref[i] + ai;
    }
    post[n] = 0.0f;
    for (int i = n - 1; i >= 0; --i) {
        float ai = (float)a[i];
        post[i] = post[i + 1] + ai;
    }
    float ans = pref[n];
    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t vmin = __riscv_vfmv_v_f_f32m4(1.0e30f, vlmax);
    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)n - i);
        vfloat32m4_t vp = __riscv_vle32_v_f32m4(pref + 1 + i, vl);
        vfloat32m4_t vq = __riscv_vle32_v_f32m4(post + 1 + i, vl);
        vfloat32m4_t vd = __riscv_vfsub_vv_f32m4(vp, vq, vl);
        vfloat32m4_t vad = __riscv_vfsgnjx_vv_f32m4(vd, vd, vl);
        vmin = __riscv_vfmin_vv_f32m4(vmin, vad, vl);
        i += vl;
    }

    vfloat32m1_t red0 = __riscv_vfmv_v_f_f32m1(1.0e30f, vlmax);
    vfloat32m1_t red = __riscv_vfredmin_vs_f32m4_f32m1(vmin, red0, vlmax);
    float vmin_s = __riscv_vfmv_f_s_f32m1_f32(red);
    if (vmin_s < ans) {
        ans = vmin_s;
    }
    return ans;
}
