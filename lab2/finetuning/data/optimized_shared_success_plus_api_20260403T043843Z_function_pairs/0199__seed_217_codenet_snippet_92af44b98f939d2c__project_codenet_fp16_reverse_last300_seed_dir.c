/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0199
 * Dataset record id: seed_217_codenet_snippet_92af44b98f939d2c
 * sample_id: seed_217_codenet_snippet_92af44b98f939d2c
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
float seed_fn_217_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    int R = 0;
    float wx = 0.0f;
    float wy = 0.0f;
    float ans = 0.0f;
    for (int L = 0; L < n; ++L) {
        if (R < L) {
            R = L;
            wx = 0.0f;
            wy = 0.0f;
        }
        while (R - L < n) {
            int idx = R % n;
            float ax = (float)xs[idx];
            float ay = (float)ys[idx];
            float oldn = wx * wx + wy * wy;
            float nx = wx + ax;
            float ny = wy + ay;
            float newn = nx * nx + ny * ny;
            if (newn >= oldn) {
                wx = nx;
                wy = ny;
                ++R;
            } else {
                break;
            }
        }
        float cur = wx * wx + wy * wy;
        if (cur > ans) ans = cur;
        int li = L % n;
        wx -= (float)xs[li];
        wy -= (float)ys[li];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_217_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    if (n <= 0) return 0.0f;

    float xsf[n];
    float ysf[n];
    int i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e16m4((unsigned long)(n - i));
        vfloat16m4_t xh = __riscv_vle16_v_f16m4(xs + i, vl);
        vfloat16m4_t yh = __riscv_vle16_v_f16m4(ys + i, vl);
        vfloat32m8_t xf = __riscv_vfwcvt_f_f_v_f32m8(xh, vl);
        vfloat32m8_t yf = __riscv_vfwcvt_f_f_v_f32m8(yh, vl);
        __riscv_vse32_v_f32m8(xsf + i, xf, vl);
        __riscv_vse32_v_f32m8(ysf + i, yf, vl);
        i += (int)vl;
    }

    int R = 0;
    int Rm = 0;
    int Lm = 0;
    float wx = 0.0f;
    float wy = 0.0f;
    float ans = 0.0f;

    for (int L = 0; L < n; ++L) {
        if (R < L) {
            R = L;
            Rm = Lm;
            wx = 0.0f;
            wy = 0.0f;
        }
        while (R - L < n) {
            float ax = xsf[Rm];
            float ay = ysf[Rm];
            float oldn = wx * wx + wy * wy;
            float nx = wx + ax;
            float ny = wy + ay;
            float newn = nx * nx + ny * ny;
            if (newn >= oldn) {
                wx = nx;
                wy = ny;
                ++R;
                ++Rm;
                if (Rm == n) Rm = 0;
            } else {
                break;
            }
        }
        float cur = wx * wx + wy * wy;
        if (cur > ans) ans = cur;
        wx -= xsf[Lm];
        wy -= ysf[Lm];
        ++Lm;
        if (Lm == n) Lm = 0;
    }
    return ans;
}
