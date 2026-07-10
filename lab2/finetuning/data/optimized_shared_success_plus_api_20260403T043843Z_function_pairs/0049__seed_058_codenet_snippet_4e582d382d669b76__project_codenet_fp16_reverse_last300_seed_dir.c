/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0049
 * Dataset record id: seed_058_codenet_snippet_4e582d382d669b76
 * sample_id: seed_058_codenet_snippet_4e582d382d669b76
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
float seed_fn_058_codenet_snip(int N, float t_time, float x, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict f) {
    float f_tmp = f[0];
    float t_t = 0.0f;
    f[1] = t_time - x;
    if (f_tmp > f[1]) {
        f_tmp = f[1];
    }
    for (int i = 0; i < N; i++) {
        float ti = (float)t[i];
        float vi = (float)v[i];
        t_t += ti;
        if (t_t - ti >= x) {
            f[i + 2] = vi + (t_t - ti - x);
        } else if (t_t >= x) {
            f[i + 2] = vi;
        } else {
            f[i + 2] = vi + (x - t_t);
        }
        if (f_tmp > f[i + 2]) {
            f_tmp = f[i + 2];
        }
    }
    return f_tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_058_codenet_snip(int N, float t_time, float x, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict f) {
    float f_tmp = f[0];
    float t_t = 0.0f;
    f[1] = t_time - x;
    if (f_tmp > f[1]) {
        f_tmp = f[1];
    }
    for (int i = 0; i < N; i++) {
        float ti = (float)t[i];
        float vi = (float)v[i];
        t_t += ti;
        if (t_t - ti >= x) {
            f[i + 2] = vi + (t_t - ti - x);
        } else if (t_t >= x) {
            f[i + 2] = vi;
        } else {
            f[i + 2] = vi + (x - t_t);
        }
    }
    if (f_tmp != f_tmp) {
        return f_tmp;
    }
    if (N > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vmin = __riscv_vfmv_v_f_f32m8(f_tmp, vlmax);
        int i = 0;
        while (i < N) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(N - i));
            vfloat32m8_t vf = __riscv_vle32_v_f32m8(f + 2 + i, vl);
            vmin = __riscv_vfmin_vv_f32m8(vmin, vf, vl);
            i += (int)vl;
        }
        vfloat32m1_t vinit = __riscv_vfmv_s_f_f32m1(f_tmp, 1);
        vfloat32m1_t vres = __riscv_vfredmin_vs_f32m8_f32m1(vmin, vinit, vlmax);
        f_tmp = __riscv_vfmv_f_s_f32m1_f32(vres);
    }
    return f_tmp;
}
