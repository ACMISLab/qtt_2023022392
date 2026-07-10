/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0202
 * Dataset record id: seed_220_codenet_snippet_52bf1e7cebfee4a5
 * sample_id: seed_220_codenet_snippet_52bf1e7cebfee4a5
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
float seed_fn_220_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    float best_sq = 0.0f;
    for (int i = 0; i < n; ++i) {
        float x = (float)xs[i];
        float y = (float)ys[i];
        float d = x * x + y * y;
        if (d > best_sq) best_sq = d;
        for (int k = 1; k < n; ++k) {
            int j = (i + k) % n;
            x += (float)xs[j];
            y += (float)ys[j];
            d = x * x + y * y;
            if (d > best_sq) best_sq = d;
        }
    }
    if (best_sq <= 0.0f) return 0.0f;
    float r = best_sq;
    for (int t = 0; t < 6; ++t) {
        r = 0.5f * (r + best_sq / r);
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_220_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    if (n <= 0) return 0.0f;

    float psx[2 * n + 1];
    float psy[2 * n + 1];
    psx[0] = 0.0f;
    psy[0] = 0.0f;

    for (int i = 0; i < n; ++i) {
        float vx = (float)xs[i];
        float vy = (float)ys[i];
        psx[i + 1] = psx[i] + vx;
        psy[i + 1] = psy[i] + vy;
    }
    for (int i = 0; i < n; ++i) {
        float vx = (float)xs[i];
        float vy = (float)ys[i];
        int dst = n + i + 1;
        psx[dst] = psx[dst - 1] + vx;
        psy[dst] = psy[dst - 1] + vy;
    }

    float best_sq = 0.0f;
    unsigned long vlmax = __riscv_vsetvl_e32m8((unsigned long)n);
    vfloat32m1_t red_init = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), 1);

    for (int i = 1; i <= n; ++i) {
        float base_x = psx[i - 1];
        float base_y = psy[i - 1];
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(-__builtin_inff(), vlmax);

        int j = i;
        int end = i + n;
        while (j < end) {
            unsigned long vl = __riscv_vsetvl_e32m8((unsigned long)(end - j));
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&psx[j], vl);
            vfloat32m8_t vy = __riscv_vle32_v_f32m8(&psy[j], vl);
            vx = __riscv_vfsub_vf_f32m8(vx, base_x, vl);
            vy = __riscv_vfsub_vf_f32m8(vy, base_y, vl);
            vfloat32m8_t v = __riscv_vfmul_vv_f32m8(vx, vx, vl);
            v = __riscv_vfmacc_vv_f32m8(v, vy, vy, vl);
            vmax = __riscv_vfmax_vv_f32m8(vmax, v, vl);
            j += (int)vl;
        }

        vfloat32m1_t red = __riscv_vfredmax_vs_f32m8_f32m1(vmax, red_init, vlmax);
        float maxi = __riscv_vfmv_f_s_f32m1_f32(red);
        if (maxi > best_sq) best_sq = maxi;
    }

    if (best_sq <= 0.0f) return 0.0f;
    float r = best_sq;
    for (int t = 0; t < 6; ++t) {
        r = 0.5f * (r + best_sq / r);
    }
    return r;
}
