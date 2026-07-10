/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0203
 * Dataset record id: seed_221_codenet_snippet_27c1f09a85cad021
 * sample_id: seed_221_codenet_snippet_27c1f09a85cad021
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
float seed_fn_221_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, int n) {
    float ans = 0.0f;
    for (int i = 0; i < n; i++) {
        float x = (float)px[i];
        float y = (float)py[i];
        float d0 = x * x + y * y;
        if (d0 > ans) ans = d0;
        for (int k = 1; k < n; k++) {
            int j = (i + k) % n;
            x += (float)px[j];
            y += (float)py[j];
            float d = x * x + y * y;
            if (d > ans) ans = d;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stdlib.h>

float seed_fn_221_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, int n) {
    float ans = 0.0f;
    if (n <= 0) return 0.0f;

    float *restrict sx = (float *)malloc((size_t)n * sizeof(float));
    float *restrict sy = (float *)malloc((size_t)n * sizeof(float));
    if (!sx || !sy) {
        free(sx);
        free(sy);
        for (int i = 0; i < n; i++) {
            float x = (float)px[i];
            float y = (float)py[i];
            float d0 = x * x + y * y;
            if (d0 > ans) ans = d0;
            for (int k = 1; k < n; k++) {
                int j = i + k;
                if (j >= n) j -= n;
                x += (float)px[j];
                y += (float)py[j];
                float d = x * x + y * y;
                if (d > ans) ans = d;
            }
        }
        return ans;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(sx + i, vz, vl);
        __riscv_vse32_v_f32m8(sy + i, vz, vl);
        i += (int)vl;
    }

    for (int k = 0; k < n; k++) {
        int split = n - k;
        float max_k = ans;

        {
            int i = 0;
            size_t vl = __riscv_vsetvl_e32m8((size_t)split);
            vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            int vec_end = split - (int)vl;
            for (; i <= vec_end; i += (int)vl) {
                vfloat16m4_t vx16 = __riscv_vle16_v_f16m4(px + k + i, vl);
                vfloat16m4_t vy16 = __riscv_vle16_v_f16m4(py + k + i, vl);
                vfloat32m8_t vx = __riscv_vfwcvt_f_f_v_f32m8(vx16, vl);
                vfloat32m8_t vy = __riscv_vfwcvt_f_f_v_f32m8(vy16, vl);

                vfloat32m8_t ax = __riscv_vle32_v_f32m8(sx + i, vl);
                vfloat32m8_t ay = __riscv_vle32_v_f32m8(sy + i, vl);
                ax = __riscv_vfadd_vv_f32m8(ax, vx, vl);
                ay = __riscv_vfadd_vv_f32m8(ay, vy, vl);
                __riscv_vse32_v_f32m8(sx + i, ax, vl);
                __riscv_vse32_v_f32m8(sy + i, ay, vl);

                vfloat32m8_t dx = __riscv_vfmul_vv_f32m8(ax, ax, vl);
                vfloat32m8_t dy = __riscv_vfmul_vv_f32m8(ay, ay, vl);
                vfloat32m8_t d = __riscv_vfadd_vv_f32m8(dx, dy, vl);
                vmax = __riscv_vfmax_vv_f32m8(vmax, d, vl);
            }

            vfloat32m1_t red = __riscv_vfredmax_vs_f32m8_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, vl), vl);
            float m = __riscv_vfmv_f_s_f32m1_f32(red);
            if (m > max_k) max_k = m;

            for (; i < split; i++) {
                float x = sx[i] + (float)px[k + i];
                float y = sy[i] + (float)py[k + i];
                sx[i] = x;
                sy[i] = y;
                float d = x * x + y * y;
                if (d > max_k) max_k = d;
            }
        }

        if (split < n) {
            int base = split;
            int len = n - split;
            int i = 0;
            size_t vl = __riscv_vsetvl_e32m8((size_t)len);
            vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            int vec_end = len - (int)vl;
            for (; i <= vec_end; i += (int)vl) {
                vfloat16m4_t vx16 = __riscv_vle16_v_f16m4(px + i, vl);
                vfloat16m4_t vy16 = __riscv_vle16_v_f16m4(py + i, vl);
                vfloat32m8_t vx = __riscv_vfwcvt_f_f_v_f32m8(vx16, vl);
                vfloat32m8_t vy = __riscv_vfwcvt_f_f_v_f32m8(vy16, vl);

                vfloat32m8_t ax = __riscv_vle32_v_f32m8(sx + base + i, vl);
                vfloat32m8_t ay = __riscv_vle32_v_f32m8(sy + base + i, vl);
                ax = __riscv_vfadd_vv_f32m8(ax, vx, vl);
                ay = __riscv_vfadd_vv_f32m8(ay, vy, vl);
                __riscv_vse32_v_f32m8(sx + base + i, ax, vl);
                __riscv_vse32_v_f32m8(sy + base + i, ay, vl);

                vfloat32m8_t dx = __riscv_vfmul_vv_f32m8(ax, ax, vl);
                vfloat32m8_t dy = __riscv_vfmul_vv_f32m8(ay, ay, vl);
                vfloat32m8_t d = __riscv_vfadd_vv_f32m8(dx, dy, vl);
                vmax = __riscv_vfmax_vv_f32m8(vmax, d, vl);
            }

            vfloat32m1_t red = __riscv_vfredmax_vs_f32m8_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, vl), vl);
            float m = __riscv_vfmv_f_s_f32m1_f32(red);
            if (m > max_k) max_k = m;

            for (; i < len; i++) {
                float x = sx[base + i] + (float)px[i];
                float y = sy[base + i] + (float)py[i];
                sx[base + i] = x;
                sy[base + i] = y;
                float d = x * x + y * y;
                if (d > max_k) max_k = d;
            }
        }

        if (max_k > ans) ans = max_k;
    }

    free(sx);
    free(sy);
    return ans;
}
