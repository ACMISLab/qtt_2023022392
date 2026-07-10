/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0015
 * Dataset record id: seed_016_codenet_snippet_914ff90985b95ad5
 * sample_id: seed_016_codenet_snippet_914ff90985b95ad5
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
void seed_fn_016_codenet_snip(const _Float16 *restrict a, int n, int k, float *restrict pre, float *restrict sum, float *restrict suf, float *restrict out)
{
    if (k < 1) {
        k = 1;
    }
    if (k > n) {
        k = n;
    }
    pre[0] = 0.0f;
    sum[0] = 0.0f;
    for (int i = 1; i <= n; ++i) {
        float x = (float)a[i - 1];
        pre[i] = pre[i - 1] + (x > 0.0f ? x : 0.0f);
        sum[i] = sum[i - 1] + x;
    }
    suf[n + 1] = 0.0f;
    for (int i = n; i >= 1; --i) {
        float x = (float)a[i - 1];
        suf[i] = suf[i + 1] + (x > 0.0f ? x : 0.0f);
    }
    float ans = 0.0f;
    for (int i = 1; i <= n - k + 1; ++i) {
        float seg = sum[i + k - 1] - sum[i - 1];
        if (seg < 0.0f) {
            seg = 0.0f;
        }
        float cand = pre[i - 1] + seg + suf[i + k];
        if (cand > ans) {
            ans = cand;
        }
    }
    out[0] = ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_016_codenet_snip(const _Float16 *restrict a, int n, int k, float *restrict pre, float *restrict sum, float *restrict suf, float *restrict out)
{
    if (k < 1) {
        k = 1;
    }
    if (k > n) {
        k = n;
    }
    pre[0] = 0.0f;
    sum[0] = 0.0f;
    for (int i = 1; i <= n; ++i) {
        float x = (float)a[i - 1];
        pre[i] = pre[i - 1] + (x > 0.0f ? x : 0.0f);
        sum[i] = sum[i - 1] + x;
    }
    suf[n + 1] = 0.0f;
    for (int i = n; i >= 1; --i) {
        float x = (float)a[i - 1];
        suf[i] = suf[i + 1] + (x > 0.0f ? x : 0.0f);
    }
    float ans = 0.0f;
    int m = n - k + 1;
    if (m > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
        vfloat32m1_t vbest = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 1;
        while (i <= m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i + 1));

            const float *pre_p = pre + (i - 1);
            const float *sum0_p = sum + (i - 1);
            const float *sum1_p = sum + (i + k - 1);
            const float *suf_p = suf + (i + k);

            vfloat32m1_t vpre = __riscv_vle32_v_f32m1(pre_p, vl);
            vfloat32m1_t vs0 = __riscv_vle32_v_f32m1(sum0_p, vl);
            vfloat32m1_t vs1 = __riscv_vle32_v_f32m1(sum1_p, vl);
            vfloat32m1_t vsuf = __riscv_vle32_v_f32m1(suf_p, vl);

            vfloat32m1_t vseg = __riscv_vfsub_vv_f32m1(vs1, vs0, vl);
            vbool32_t mneg = __riscv_vmflt_vf_f32m1_b32(vseg, 0.0f, vl);
            vseg = __riscv_vfmerge_vfm_f32m1(vseg, 0.0f, mneg, vl);

            vfloat32m1_t vcand = __riscv_vfadd_vv_f32m1(vpre, vseg, vl);
            vcand = __riscv_vfadd_vv_f32m1(vcand, vsuf, vl);

            vbest = __riscv_vfmax_vv_f32m1(vbest, vcand, vl);
            i += (int)vl;
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vbest, vinit, vlmax);
        ans = __riscv_vfmv_f_s_f32m1_f32(vred);
    }
    out[0] = ans;
}
