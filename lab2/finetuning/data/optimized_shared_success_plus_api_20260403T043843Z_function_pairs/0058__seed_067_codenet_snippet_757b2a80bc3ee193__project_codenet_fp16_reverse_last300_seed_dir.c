/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0058
 * Dataset record id: seed_067_codenet_snippet_757b2a80bc3ee193
 * sample_id: seed_067_codenet_snippet_757b2a80bc3ee193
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
float seed_fn_067_codenet_snip(float *restrict vmax, float *restrict v0, const _Float16 *restrict t, const _Float16 *restrict v, int N) {
    float res = 0.0f;
    if (N <= 0) {
        return res;
    }
    vmax[N - 1] = 0.0f;
    for (int i = N - 1; i > 0; --i) {
        float vi = (float)v[i];
        float ti = (float)t[i];
        float cand = ti + vmax[i];
        vmax[i - 1] = vi < cand ? vi : cand;
    }
    float t0 = (float)t[0];
    float vlim0 = (float)v[0] < vmax[0] ? (float)v[0] : vmax[0];
    if (t0 <= vlim0) {
        v0[0] = t0;
    } else {
        v0[0] = vlim0;
    }
    for (int i = 0; i < N; ++i) {
        res += vmax[i];
    }
    return res + v0[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_067_codenet_snip(float *restrict vmax, float *restrict v0, const _Float16 *restrict t, const _Float16 *restrict v, int N) {
    if (N <= 0) {
        return 0.0f;
    }
    vmax[N - 1] = 0.0f;
    for (int i = N - 1; i > 0; --i) {
        float vi = (float)v[i];
        float ti = (float)t[i];
        float cand = ti + vmax[i];
        vmax[i - 1] = vi < cand ? vi : cand;
    }
    float t0 = (float)t[0];
    float vlim0 = (float)v[0] < vmax[0] ? (float)v[0] : vmax[0];
    if (t0 <= vlim0) {
        v0[0] = t0;
    } else {
        v0[0] = vlim0;
    }

    size_t n = (size_t)N;
    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(vmax + i, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vx, vl);
        i += vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float res = __riscv_vfmv_f_s_f32m1_f32(vred);

    return res + v0[0];
}
