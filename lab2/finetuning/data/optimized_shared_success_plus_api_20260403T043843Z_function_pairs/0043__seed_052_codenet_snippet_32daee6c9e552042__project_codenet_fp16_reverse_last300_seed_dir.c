/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0043
 * Dataset record id: seed_052_codenet_snippet_32daee6c9e552042
 * sample_id: seed_052_codenet_snippet_32daee6c9e552042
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
void seed_fn_052_codenet_snip(int n, const _Float16 *restrict v, const _Float16 *restrict t, float cur, float *restrict inc_out, float *restrict dec_out) {
    for (int i = 0; i < n; i++) {
        float out = (float)v[i];
        float dt = 0.0f;
        for (int j = i + 1; j < n; j++) {
            float cand = (float)v[j] + dt;
            if (cand < out) {
                out = cand;
            }
            dt += (float)t[j];
        }
        float a = (float)v[i] - cur;
        float b = (float)t[i];
        float c = (out + (float)t[i] - cur) * 0.5f;
        float inc = a;
        if (b < inc) {
            inc = b;
        }
        if (c < inc) {
            inc = c;
        }
        float dec = cur + inc - out;
        if (dec < 0.0f) {
            dec = 0.0f;
        }
        inc_out[i] = inc;
        dec_out[i] = dec;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_052_codenet_snip(int n, const _Float16 *restrict v, const _Float16 *restrict t, float cur, float *restrict inc_out, float *restrict dec_out) {
    size_t vlmax = __riscv_vsetvl_e16m1((size_t)-1);
    vfloat32m2_t vzero32 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    for (int i = 0; i < n; i++) {
        float out0 = (float)v[i];
        float dt_base = 0.0f;

        vfloat32m2_t vmin_acc = __riscv_vfmv_v_f_f32m2(out0, vlmax);

        for (int j = i + 1; j < n; j += (int)vlmax) {
            int rem = n - j;
            vuint32m2_t vid = __riscv_vid_v_u32m2(vlmax);
            vbool16_t m = __riscv_vmsltu_vx_u32m2_b16(vid, (unsigned)rem, vlmax);

            vfloat16m1_t vv16 = __riscv_vle16_v_f16m1_m(m, v + j, vlmax);
            vfloat16m1_t tt16 = __riscv_vle16_v_f16m1_m(m, t + j, vlmax);

            vfloat32m2_t vv = __riscv_vfwcvt_f_f_v_f32m2(vv16, vlmax);
            vfloat32m2_t tt = __riscv_vfwcvt_f_f_v_f32m2(tt16, vlmax);

            vfloat32m2_t ps = tt;
            for (size_t off = 1; off < vlmax; off <<= 1) {
                vfloat32m2_t sh = __riscv_vslideup_vx_f32m2(vzero32, ps, off, vlmax);
                ps = __riscv_vfadd_vv_f32m2(ps, sh, vlmax);
            }

            vfloat32m2_t ps_last = __riscv_vslidedown_vx_f32m2(ps, vlmax - 1, vlmax);
            float chunk_sum = __riscv_vfmv_f_s_f32m2_f32(ps_last);

            vfloat32m2_t dt_off = __riscv_vslideup_vx_f32m2(vzero32, ps, 1, vlmax);
            vfloat32m2_t vdt = __riscv_vfadd_vf_f32m2(dt_off, dt_base, vlmax);
            vfloat32m2_t cand = __riscv_vfadd_vv_f32m2(vv, vdt, vlmax);

            vmin_acc = __riscv_vfmin_vv_f32m2_m(m, vmin_acc, cand, vlmax);
            dt_base += chunk_sum;
        }

        vfloat32m1_t red = __riscv_vfredmin_vs_f32m2_f32m1(vmin_acc, __riscv_vfmv_v_f_f32m1(__builtin_inff(), 1), vlmax);
        float out = __riscv_vfmv_f_s_f32m1_f32(red);

        float vi = (float)v[i];
        float ti = (float)t[i];
        float a = vi - cur;
        float c = (out + ti - cur) * 0.5f;
        float inc = a;
        if (ti < inc) {
            inc = ti;
        }
        if (c < inc) {
            inc = c;
        }
        float dec = cur + inc - out;
        if (dec < 0.0f) {
            dec = 0.0f;
        }
        inc_out[i] = inc;
        dec_out[i] = dec;
    }
}
