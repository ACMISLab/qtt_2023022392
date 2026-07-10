/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0051
 * Dataset record id: seed_060_codenet_snippet_1731469eb02bc8b1
 * sample_id: seed_060_codenet_snippet_1731469eb02bc8b1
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
float seed_fn_060_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict lim, int lim_len) {
    int sumt = 0;
    for (int i = 0; i < n; ++i) {
        sumt += (int)((float)t[i] * 2.0f);
    }
    int used = sumt + 1;
    if (used > lim_len) {
        used = lim_len;
    }
    for (int i = 0; i < used; ++i) {
        lim[i] = 1000000.0f;
    }
    int nowt = 0;
    for (int i = 0; i < n; ++i) {
        float nowv = (float)v[i];
        for (int j = 0; j <= nowt; ++j) {
            int idx = nowt - j;
            if (idx >= 0 && idx < used && lim[idx] > nowv) {
                lim[idx] = nowv;
            }
            nowv += 0.5f;
        }
        int ti2 = (int)((float)t[i] * 2.0f);
        for (int j = nowt; j <= nowt + ti2; ++j) {
            if (j >= 0 && j < used) {
                float vi = (float)v[i];
                if (lim[j] > vi) {
                    lim[j] = vi;
                }
            }
        }
        nowt += ti2;
        nowv = (float)v[i];
        for (int j = nowt; j < used; ++j) {
            if (lim[j] > nowv) {
                lim[j] = nowv;
            }
            nowv += 0.5f;
        }
    }
    float ans = 0.0f;
    for (int i = 1; i < used; ++i) {
        ans += 0.25f * (lim[i - 1] + lim[i]);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_060_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict lim, int lim_len) {
    int sumt = 0;
    for (int i = 0; i < n; ++i) {
        sumt += (int)((float)t[i] * 2.0f);
    }
    int used = sumt + 1;
    if (used > lim_len) {
        used = lim_len;
    }
    for (int i = 0; i < used;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(used - i));
        vfloat32m8_t vfill = __riscv_vfmv_v_f_f32m8(1000000.0f, vl);
        __riscv_vse32_v_f32m8(lim + i, vfill, vl);
        i += (int)vl;
    }
    int nowt = 0;
    for (int i = 0; i < n; ++i) {
        float vi = (float)v[i];
        if (nowt >= 0 && used > 0) {
            int idx_max = nowt;
            if (idx_max >= used) {
                idx_max = used - 1;
            }
            if (idx_max >= 0) {
                float base = vi + 0.5f * (float)nowt;
                int idx = 0;
                while (idx <= idx_max) {
                    int remaining = idx_max - idx + 1;
                    size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
                    vfloat32m8_t vlim = __riscv_vle32_v_f32m8(lim + idx, vl);

                    vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
                    vid = __riscv_vadd_vx_u32m8(vid, (uint32_t)idx, vl);
                    vfloat32m8_t fidx = __riscv_vfcvt_f_xu_v_f32m8(vid, vl);
                    vfloat32m8_t scaled = __riscv_vfmul_vf_f32m8(fidx, 0.5f, vl);
                    vfloat32m8_t vcand = __riscv_vfrsub_vf_f32m8(scaled, base, vl);

                    vbool4_t m = __riscv_vmfgt_vv_f32m8_b4(vlim, vcand, vl);
                    __riscv_vse32_v_f32m8_m(m, lim + idx, vcand, vl);
                    idx += (int)vl;
                }
            }
        }
        int ti2 = (int)((float)t[i] * 2.0f);
        if (ti2 >= 0 && used > 0) {
            int j = nowt;
            int j_end = nowt + ti2;
            if (j < 0) {
                j = 0;
            }
            if (j_end >= used) {
                j_end = used - 1;
            }
            if (j <= j_end) {
                int count = j_end - j + 1;
                while (count > 0) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)count);
                    vfloat32m8_t vlim = __riscv_vle32_v_f32m8(lim + j, vl);
                    vbool4_t m = __riscv_vmfgt_vf_f32m8_b4(vlim, vi, vl);
                    vfloat32m8_t vvi = __riscv_vfmv_v_f_f32m8(vi, vl);
                    __riscv_vse32_v_f32m8_m(m, lim + j, vvi, vl);
                    j += (int)vl;
                    count -= (int)vl;
                }
            }
        }
        nowt += ti2;
        if (nowt < used && used > 0) {
            int j = nowt;
            int j_end = used - 1;
            if (j < 0) {
                j = 0;
            }
            int offset0 = j - nowt;
            int remaining = j_end - j + 1;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
                vfloat32m8_t vlim = __riscv_vle32_v_f32m8(lim + j, vl);

                vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
                vfloat32m8_t flane = __riscv_vfcvt_f_xu_v_f32m8(vid, vl);
                vfloat32m8_t foff = __riscv_vfadd_vf_f32m8(flane, (float)offset0, vl);
                vfloat32m8_t scaled = __riscv_vfmul_vf_f32m8(foff, 0.5f, vl);
                vfloat32m8_t vcand = __riscv_vfadd_vf_f32m8(scaled, vi, vl);

                vbool4_t m = __riscv_vmfgt_vv_f32m8_b4(vlim, vcand, vl);
                __riscv_vse32_v_f32m8_m(m, lim + j, vcand, vl);

                j += (int)vl;
                offset0 += (int)vl;
                remaining -= (int)vl;
            }
        }
    }
    float ans = 0.0f;
    if (used > 1) {
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
        int i = 1;
        while (i < used) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(used - i));
            vfloat32m8_t va = __riscv_vle32_v_f32m8(lim + i - 1, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(lim + i, vl);
            vfloat32m8_t vpair = __riscv_vfadd_vv_f32m8(va, vb, vl);
            vfloat32m8_t vterm = __riscv_vfmul_vf_f32m8(vpair, 0.25f, vl);
            vsum = __riscv_vfadd_vv_f32m8(vsum, vterm, vl);
            i += (int)vl;
        }
        vfloat32m1_t vinit = __riscv_vfmv_s_f_f32m1(0.0f, 1);
        vfloat32m1_t vres = __riscv_vfredosum_vs_f32m8_f32m1(vsum, vinit, vlmax);
        ans = __riscv_vfmv_f_s_f32m1_f32(vres);
    }
    return ans;
}
