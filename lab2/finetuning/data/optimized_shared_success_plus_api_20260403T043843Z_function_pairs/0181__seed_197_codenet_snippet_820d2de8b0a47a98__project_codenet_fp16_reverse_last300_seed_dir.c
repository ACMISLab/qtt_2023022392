/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0181
 * Dataset record id: seed_197_codenet_snippet_820d2de8b0a47a98
 * sample_id: seed_197_codenet_snippet_820d2de8b0a47a98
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
float seed_fn_197_codenet_snip(const _Float16 *restrict p, float *restrict dp, int n) {
    int stride = n + 1;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n; ++j) {
            dp[i * stride + j] = 0.0f;
        }
    }
    dp[0] = 1.0f;
    for (int i = 0; i < n; ++i) {
        float pi = (float)p[i];
        float qi = 1.0f - pi;
        for (int j = 0; j < n; ++j) {
            float cur = dp[i * stride + j];
            dp[(i + 1) * stride + (j + 1)] += pi * cur;
            dp[(i + 1) * stride + j] += qi * cur;
        }
    }
    float res = 0.0f;
    for (int j = (n + 1) / 2; j <= n; ++j) {
        res += dp[n * stride + j];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_197_codenet_snip(const _Float16 *restrict p, float *restrict dp, int n) {
    int stride = n + 1;

    size_t total = (size_t)(n + 1) * (size_t)(n + 1);
    for (size_t idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m1(total - idx);
        __riscv_vse32_v_f32m1(dp + idx, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        idx += vl;
    }

    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        float pi = (float)p[i];
        float qi = 1.0f - pi;

        const float *cur = dp + (size_t)i * (size_t)stride;
        float *next = dp + (size_t)(i + 1) * (size_t)stride;

        size_t j = 0;
        while (j < (size_t)n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n - j);
            vfloat32m1_t vcur = __riscv_vle32_v_f32m1(cur + j, vl);
            vfloat32m1_t vpi = __riscv_vfmul_vf_f32m1(vcur, pi, vl);
            vfloat32m1_t vqi = __riscv_vfmul_vf_f32m1(vcur, qi, vl);

            vfloat32m1_t vnext1 = __riscv_vle32_v_f32m1(next + (j + 1), vl);
            vnext1 = __riscv_vfadd_vv_f32m1(vnext1, vpi, vl);
            __riscv_vse32_v_f32m1(next + (j + 1), vnext1, vl);

            vfloat32m1_t vnext0 = __riscv_vle32_v_f32m1(next + j, vl);
            vnext0 = __riscv_vfadd_vv_f32m1(vnext0, vqi, vl);
            __riscv_vse32_v_f32m1(next + j, vnext0, vl);

            j += vl;
        }
    }

    int start = (n + 1) / 2;
    const float *last = dp + (size_t)n * (size_t)stride + (size_t)start;
    size_t count = (size_t)(n - start + 1);
    if (count == 0) {
        return 0.0f;
    }

    size_t vl = __riscv_vsetvl_e32m1(count);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

    size_t j = 0;
    while (j + vl <= count) {
        vfloat32m1_t v = __riscv_vle32_v_f32m1(last + j, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
        j += vl;
    }

    size_t rem = count - j;
    if (rem) {
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, rem, vl);
        vfloat32m1_t v = __riscv_vle32_v_f32m1_mu(m, __riscv_vfmv_v_f_f32m1(0.0f, vl), last + j, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
    }

    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
}
