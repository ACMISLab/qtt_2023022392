/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0247
 * Dataset record id: seed_266_codenet_snippet_2a062f497ee6ae94
 * sample_id: seed_266_codenet_snippet_2a062f497ee6ae94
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
double seed_fn_266_codenet_snip(const _Float16 *restrict v, int n, int k) {
    if (n <= 0 || k <= 0 || k > n) {
        return 0.0;
    }
    float pre[n + 1];
    pre[0] = 0.0f;
    for (int i = 0; i < n; i++) {
        float x = (float)v[i];
        pre[i + 1] = pre[i] + x;
    }
    float ans = 0.0f;
    for (int i = k; i <= n; i++) {
        float cur = pre[i] - pre[i - k];
        if (cur > ans) {
            ans = cur;
        }
    }
    return (double)ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_266_codenet_snip(const _Float16 *restrict v, int n, int k) {
    if (n <= 0 || k <= 0 || k > n) {
        return 0.0;
    }

    const size_t kk = (size_t)k;
    const size_t mm = (size_t)(n - k + 1);

    size_t vlmax = __riscv_vsetvl_e16mf2(kk);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    for (size_t i = 0; i < kk;) {
        size_t vl = __riscv_vsetvl_e16mf2(kk - i);
        vfloat16mf2_t v16 = __riscv_vle16_v_f16mf2(v + i, vl);
        vfloat32m1_t vf = __riscv_vfwcvt_f_f_v_f32m1(v16, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vf, vl);
        i += vl;
    }
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vsum_vec = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float cur = __riscv_vfmv_f_s_f32m1_f32(vsum_vec);

    float best = (cur > 0.0f) ? cur : 0.0f;
    if (mm == 1) {
        return (double)best;
    }

    size_t vlm = __riscv_vsetvl_e32m1(mm);
    vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(best, vlm);
    const size_t dlen = mm - 1;

    for (size_t i = 0; i < dlen;) {
        size_t vl = __riscv_vsetvl_e16mf2(dlen - i);

        vfloat16mf2_t vlo16 = __riscv_vle16_v_f16mf2(v + i, vl);
        vfloat16mf2_t vhi16 = __riscv_vle16_v_f16mf2(v + i + kk, vl);
        vfloat32m1_t vlo = __riscv_vfwcvt_f_f_v_f32m1(vlo16, vl);
        vfloat32m1_t vhi = __riscv_vfwcvt_f_f_v_f32m1(vhi16, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vhi, vlo, vl);

        vfloat32m1_t vps = vdiff;
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vfloat32m1_t vshift = __riscv_vslideup_vx_f32m1(vz, vps, off, vl);
            vps = __riscv_vfadd_vv_f32m1(vps, vshift, vl);
        }

        vfloat32m1_t vcur = __riscv_vfmv_v_f_f32m1(cur, vl);
        vfloat32m1_t vwin = __riscv_vfadd_vv_f32m1(vcur, vps, vl);
        vmax = __riscv_vfmax_vv_f32m1(vmax, vwin, vl);

        vfloat32m1_t vlast = __riscv_vslidedown_vx_f32m1(vps, vl - 1, vl);
        cur += __riscv_vfmv_f_s_f32m1_f32(vlast);

        i += vl;
    }

    vfloat32m1_t vneg_inf = __riscv_vfmv_v_f_f32m1(-INFINITY, vlm);
    vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vneg_inf, vlm);
    best = __riscv_vfmv_f_s_f32m1_f32(vred);
    return (double)best;
}
