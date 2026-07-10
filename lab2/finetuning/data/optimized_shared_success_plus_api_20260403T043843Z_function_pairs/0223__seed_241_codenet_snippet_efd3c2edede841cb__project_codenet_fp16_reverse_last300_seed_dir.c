/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0223
 * Dataset record id: seed_241_codenet_snippet_efd3c2edede841cb
 * sample_id: seed_241_codenet_snippet_efd3c2edede841cb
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
float seed_fn_241_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict perm, int n, int rounds) {
    float dist = 0.0f;
    for (int mm = 0; mm < rounds; mm++) {
        int base = mm * n;
        for (int i = 1; i < n; i++) {
            int ia = perm[base + i - 1];
            int ib = perm[base + i];
            float x0 = (float)x[ia];
            float x1 = (float)x[ib];
            float y0 = (float)y[ia];
            float y1 = (float)y[ib];
            float dx = x1 - x0;
            float dy = y1 - y0;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 3; k++) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            dist += r;
        }
    }
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_241_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict perm, int n, int rounds) {
    float dist = 0.0f;
    for (int mm = 0; mm < rounds; mm++) {
        int base = mm * n;
        int count = n - 1;
        if (count <= 0) {
            continue;
        }

        const int *p = perm + base;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 1;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t via_s = __riscv_vle32_v_i32m1(p + (i - 1), vl);
            vint32m1_t vib_s = __riscv_vle32_v_i32m1(p + i, vl);
            vuint32m1_t via = __riscv_vreinterpret_v_i32m1_u32m1(via_s);
            vuint32m1_t vib = __riscv_vreinterpret_v_i32m1_u32m1(vib_s);
            vuint32m1_t offa = __riscv_vsll_vx_u32m1(via, 1, vl);
            vuint32m1_t offb = __riscv_vsll_vx_u32m1(vib, 1, vl);

            vfloat16mf2_t x0_h = __riscv_vloxei32_v_f16mf2(x, offa, vl);
            vfloat16mf2_t x1_h = __riscv_vloxei32_v_f16mf2(x, offb, vl);
            vfloat16mf2_t y0_h = __riscv_vloxei32_v_f16mf2(y, offa, vl);
            vfloat16mf2_t y1_h = __riscv_vloxei32_v_f16mf2(y, offb, vl);

            vfloat32m1_t x0 = __riscv_vfwcvt_f_f_v_f32m1(x0_h, vl);
            vfloat32m1_t x1 = __riscv_vfwcvt_f_f_v_f32m1(x1_h, vl);
            vfloat32m1_t y0 = __riscv_vfwcvt_f_f_v_f32m1(y0_h, vl);
            vfloat32m1_t y1 = __riscv_vfwcvt_f_f_v_f32m1(y1_h, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(x1, x0, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(y1, y0, vl);
            vfloat32m1_t s = __riscv_vfadd_vv_f32m1(
                __riscv_vfmul_vv_f32m1(dx, dx, vl),
                __riscv_vfmul_vv_f32m1(dy, dy, vl),
                vl);

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(s, 0.0f, vl);
            vfloat32m1_t r = __riscv_vmerge_vvm_f32m1(vzero, s, mpos, vl);

            vfloat32m1_t eps = __riscv_vfmv_v_f_f32m1(1.0e-12f, vl);
            for (int k = 0; k < 3; k++) {
                vfloat32m1_t denom = __riscv_vfadd_vv_f32m1(r, eps, vl);
                vfloat32m1_t frac = __riscv_vfdiv_vv_f32m1(s, denom, vl);
                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(r, frac, vl);
                r = __riscv_vfmul_vf_f32m1(sum, 0.5f, vl);
            }

            vsum = __riscv_vfadd_vv_f32m1(vsum, r, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vfloat32m1_t vred0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vdist = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vred0, vlmax);
        dist += __riscv_vfmv_f_s_f32m1_f32(vdist);
    }
    return dist;
}
