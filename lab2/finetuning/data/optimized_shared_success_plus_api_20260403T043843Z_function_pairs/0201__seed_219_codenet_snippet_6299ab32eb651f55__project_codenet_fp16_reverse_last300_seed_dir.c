/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0201
 * Dataset record id: seed_219_codenet_snippet_6299ab32eb651f55
 * sample_id: seed_219_codenet_snippet_6299ab32eb651f55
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
float seed_fn_219_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    float ans = 0.0f;
    for (int len = 1; len <= n; ++len) {
        for (int i = 0; i <= n - len; ++i) {
            int l = i;
            int r = i + len - 1;
            float cx = 0.0f;
            float cy = 0.0f;
            for (int j = l; j <= r; ++j) {
                float vx = (float)xs[j];
                float vy = (float)ys[j];
                cx += vx;
                cy += vy;
            }
            float v = cx * cx + cy * cy;
            if (v > ans) ans = v;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_219_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    if (n <= 0) return 0.0f;

    float psx[n + 1];
    float psy[n + 1];
    psx[0] = 0.0f;
    psy[0] = 0.0f;
    for (int i = 0; i < n; ++i) {
        float vx = (float)xs[i];
        float vy = (float)ys[i];
        psx[i + 1] = psx[i] + vx;
        psy[i + 1] = psy[i] + vy;
    }

    float ans = 0.0f;
    unsigned long vlmax = __riscv_vsetvl_e32m8((unsigned long)n);
    vfloat32m1_t red_init = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), 1);

    for (int l = 0; l < n; ++l) {
        float base_x = psx[l];
        float base_y = psy[l];
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(-__builtin_inff(), vlmax);

        int r = l + 1;
        int end = n + 1;
        while (r < end) {
            unsigned long vl = __riscv_vsetvl_e32m8((unsigned long)(end - r));
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&psx[r], vl);
            vfloat32m8_t vy = __riscv_vle32_v_f32m8(&psy[r], vl);
            vx = __riscv_vfsub_vf_f32m8(vx, base_x, vl);
            vy = __riscv_vfsub_vf_f32m8(vy, base_y, vl);
            vfloat32m8_t v = __riscv_vfmul_vv_f32m8(vx, vx, vl);
            v = __riscv_vfmacc_vv_f32m8(v, vy, vy, vl);
            vmax = __riscv_vfmax_vv_f32m8(vmax, v, vl);
            r += (int)vl;
        }

        vfloat32m1_t red = __riscv_vfredmax_vs_f32m8_f32m1(vmax, red_init, vlmax);
        float max_l = __riscv_vfmv_f_s_f32m1_f32(red);
        if (max_l > ans) ans = max_l;
    }

    return ans;
}
