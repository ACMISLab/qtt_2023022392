/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0193
 * Dataset record id: seed_211_codenet_snippet_8f7f65beec1bec36
 * sample_id: seed_211_codenet_snippet_8f7f65beec1bec36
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
float seed_fn_211_codenet_snip(const _Float16 *restrict in, int n) {
    if (n <= 0) return 0.0f;
    long long lcm_v = 1;
    for (int i = 0; i < n; ++i) {
        float ai_f = (float)in[i];
        long long ai = (long long)(ai_f < 0.0f ? -ai_f : ai_f);
        if (ai < 1) ai = 1;
        if (i == 0) {
            lcm_v = ai;
        } else {
            long long a = lcm_v;
            long long b = ai;
            while (b != 0) {
                long long t = a % b;
                a = b;
                b = t;
            }
            long long g = a == 0 ? 1 : a;
            lcm_v = (lcm_v / g) * ai;
            if (lcm_v < 1) lcm_v = 1;
        }
    }
    float c_sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ai_f = (float)in[i];
        long long ai = (long long)(ai_f < 0.0f ? -ai_f : ai_f);
        if (ai < 1) ai = 1;
        c_sum += (float)lcm_v / (float)ai;
    }
    return (float)lcm_v / (c_sum + 1.0e-6f);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_211_codenet_snip(const _Float16 *restrict in, int n) {
    if (n <= 0) return 0.0f;
    long long lcm_v = 1;
    for (int i = 0; i < n; ++i) {
        float ai_f = (float)in[i];
        long long ai = (long long)(ai_f < 0.0f ? -ai_f : ai_f);
        if (ai < 1) ai = 1;
        if (i == 0) {
            lcm_v = ai;
        } else {
            long long a = lcm_v;
            long long b = ai;
            while (b != 0) {
                long long t = a % b;
                a = b;
                b = t;
            }
            long long g = a == 0 ? 1 : a;
            lcm_v = (lcm_v / g) * ai;
            if (lcm_v < 1) lcm_v = 1;
        }
    }
    const float lcm_f = (float)lcm_v;
    size_t idx = 0;
    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    while (idx < (size_t)n) {
        const size_t vl = __riscv_vsetvl_e16m2((size_t)n - idx);

        vfloat16m2_t v_in = __riscv_vle16_v_f16m2(in + idx, vl);
        vfloat32m4_t v_abs = __riscv_vfabs_v_f32m4(__riscv_vfwcvt_f_f_v_f32m4(v_in, vl), vl);

        vint32m4_t v_ai = __riscv_vfcvt_rtz_x_f_v_i32m4(v_abs, vl);
        v_ai = __riscv_vmax_vx_i32m4(v_ai, 1, vl);

        vfloat32m4_t v_denom = __riscv_vfcvt_f_x_v_f32m4(v_ai, vl);
        vfloat32m4_t v_num = __riscv_vfmv_v_f_f32m4(lcm_f, vl);
        vfloat32m4_t v_term = __riscv_vfdiv_vv_f32m4(v_num, v_denom, vl);
        vsum = __riscv_vfadd_vv_f32m4(vsum, v_term, vl);

        idx += vl;
    }

    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m4_f32m1(vsum, v0, vlmax);
    const float c_sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    return (float)lcm_v / (c_sum + 1.0e-6f);
}
