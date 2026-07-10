/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0059
 * Dataset record id: seed_068_codenet_snippet_2a3f6f3fa73f268b
 * sample_id: seed_068_codenet_snippet_2a3f6f3fa73f268b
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
float seed_fn_068_codenet_snip(float *restrict ans, const _Float16 *restrict T, const _Float16 *restrict V, int N, int tsum2) {
    int s2 = 0;
    for (int i = 0; i < N; ++i) {
        float Ti = (float)T[i];
        float Vi = (float)V[i];
        int dur2 = (int)(Ti * 2.0f);
        if (dur2 < 0) {
            dur2 = 0;
        }
        int t2 = s2 + dur2;
        if (t2 > tsum2) {
            t2 = tsum2;
        }
        for (int x2 = s2; x2 >= 0; --x2) {
            float cand = Vi + 0.5f * (float)(s2 - x2);
            if (cand < ans[x2]) {
                ans[x2] = cand;
            }
        }
        for (int x2 = t2; x2 <= tsum2; ++x2) {
            float cand = Vi + 0.5f * (float)(x2 - t2);
            if (cand < ans[x2]) {
                ans[x2] = cand;
            }
        }
        for (int x2 = s2; x2 <= t2; ++x2) {
            if (Vi < ans[x2]) {
                ans[x2] = Vi;
            }
        }
        s2 = t2;
    }
    float ss = 0.0f;
    for (int i = 0; i <= tsum2; ++i) {
        ss += ans[i];
    }
    return ss;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_068_codenet_snip(float *restrict ans, const _Float16 *restrict T, const _Float16 *restrict V, int N, int tsum2) {
    int s2 = 0;
    for (int i = 0; i < N; ++i) {
        float Ti = (float)T[i];
        float Vi = (float)V[i];
        int dur2 = (int)(Ti * 2.0f);
        if (dur2 < 0) {
            dur2 = 0;
        }
        int t2 = s2 + dur2;
        if (t2 > tsum2) {
            t2 = tsum2;
        }

        if (s2 >= 0) {
            size_t count = (size_t)s2 + 1u;
            vfloat32m1_t vs2f = __riscv_vfmv_v_f_f32m1((float)s2, __riscv_vsetvl_e32m1(count));
            for (size_t x = 0; x < count;) {
                size_t vl = __riscv_vsetvl_e32m1(count - x);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)x, vl);
                vfloat32m1_t x2f = __riscv_vfcvt_f_xu_v_f32m1(vid, vl);
                vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(vs2f, x2f, vl);
                vfloat32m1_t cand = __riscv_vfmul_vf_f32m1(diff, 0.5f, vl);
                cand = __riscv_vfadd_vf_f32m1(cand, Vi, vl);

                vfloat32m1_t a = __riscv_vle32_v_f32m1(ans + x, vl);
                vbool32_t m = __riscv_vmflt_vv_f32m1_b32(cand, a, vl);
                vfloat32m1_t out = __riscv_vmerge_vvm_f32m1(a, cand, m, vl);
                __riscv_vse32_v_f32m1(ans + x, out, vl);
                x += vl;
            }
        }

        if (t2 <= tsum2) {
            size_t start = (size_t)t2;
            size_t count = (size_t)(tsum2 - t2) + 1u;
            for (size_t off = 0; off < count;) {
                size_t vl = __riscv_vsetvl_e32m1(count - off);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)off, vl);
                vfloat32m1_t kf = __riscv_vfcvt_f_xu_v_f32m1(vid, vl);
                vfloat32m1_t cand = __riscv_vfmul_vf_f32m1(kf, 0.5f, vl);
                cand = __riscv_vfadd_vf_f32m1(cand, Vi, vl);

                vfloat32m1_t a = __riscv_vle32_v_f32m1(ans + start + off, vl);
                vbool32_t m = __riscv_vmflt_vv_f32m1_b32(cand, a, vl);
                vfloat32m1_t out = __riscv_vmerge_vvm_f32m1(a, cand, m, vl);
                __riscv_vse32_v_f32m1(ans + start + off, out, vl);
                off += vl;
            }
        }

        if (s2 <= t2) {
            size_t start = (size_t)s2;
            size_t count = (size_t)(t2 - s2) + 1u;
            for (size_t off = 0; off < count;) {
                size_t vl = __riscv_vsetvl_e32m1(count - off);
                vfloat32m1_t a = __riscv_vle32_v_f32m1(ans + start + off, vl);
                vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(a, Vi, vl);
                vfloat32m1_t out = __riscv_vfmerge_vfm_f32m1(a, Vi, m, vl);
                __riscv_vse32_v_f32m1(ans + start + off, out, vl);
                off += vl;
            }
        }

        s2 = t2;
    }

    size_t count = (size_t)tsum2 + 1u;
    size_t vlmax = __riscv_vsetvl_e32m1(count);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (size_t i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1(count - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(ans + i, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vx, vl);
        i += vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
}
