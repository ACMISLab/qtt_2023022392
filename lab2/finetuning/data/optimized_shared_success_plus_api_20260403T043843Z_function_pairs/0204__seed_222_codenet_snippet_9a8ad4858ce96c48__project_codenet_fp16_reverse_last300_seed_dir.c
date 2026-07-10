/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0204
 * Dataset record id: seed_222_codenet_snippet_9a8ad4858ce96c48
 * sample_id: seed_222_codenet_snippet_9a8ad4858ce96c48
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
float seed_fn_222_codenet_snip(const _Float16 *restrict xbuf, const _Float16 *restrict ybuf, int n) {
    float ans = 0.0f;
    for (int theta = 0; theta <= 720; theta++) {
        float dirx = (float)((theta % 360) - 180) / 180.0f;
        float diry = (float)(((theta + 90) % 360) - 180) / 180.0f;
        float xs = 0.0f;
        float ys = 0.0f;
        for (int i = 0; i < n; i++) {
            float x = (float)xbuf[i];
            float y = (float)ybuf[i];
            if (dirx * x + diry * y > 0.0f) {
                xs += x;
                ys += y;
            }
        }
        float v = xs * xs + ys * ys;
        if (v > ans) ans = v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_222_codenet_snip(const _Float16 *restrict xbuf, const _Float16 *restrict ybuf, int n) {
    if (n <= 0) return 0.0f;

    const size_t vl = __riscv_vsetvl_e16m4((size_t)n);
    float ans = 0.0f;

    for (int theta = 0; theta <= 720; theta++) {
        const float dirx = (float)((theta % 360) - 180) / 180.0f;
        const float diry = (float)(((theta + 90) % 360) - 180) / 180.0f;

        vfloat32m8_t vxacc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        vfloat32m8_t vyacc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        float xs_tail = 0.0f;
        float ys_tail = 0.0f;

        int i = 0;
        int vec_end = n - (int)vl;
        for (; i <= vec_end; i += (int)vl) {
            vfloat16m4_t x16 = __riscv_vle16_v_f16m4(xbuf + i, vl);
            vfloat16m4_t y16 = __riscv_vle16_v_f16m4(ybuf + i, vl);
            vfloat32m8_t x = __riscv_vfwcvt_f_f_v_f32m8(x16, vl);
            vfloat32m8_t y = __riscv_vfwcvt_f_f_v_f32m8(y16, vl);

            vfloat32m8_t dot = __riscv_vfmul_vf_f32m8(x, dirx, vl);
            dot = __riscv_vfmacc_vf_f32m8(dot, diry, y, vl);
            vbool4_t m_pos = __riscv_vmfgt_vf_f32m8_b4(dot, 0.0f, vl);

            vxacc = __riscv_vfadd_vv_f32m8_m(m_pos, vxacc, x, vl);
            vyacc = __riscv_vfadd_vv_f32m8_m(m_pos, vyacc, y, vl);
        }
        for (; i < n; i++) {
            float x = (float)xbuf[i];
            float y = (float)ybuf[i];
            if (dirx * x + diry * y > 0.0f) {
                xs_tail += x;
                ys_tail += y;
            }
        }

        (void)__riscv_vsetvl_e32m1(1);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t xsum_v = __riscv_vfredosum_vs_f32m8_f32m1(vxacc, vzero, vl);
        vfloat32m1_t ysum_v = __riscv_vfredosum_vs_f32m8_f32m1(vyacc, vzero, vl);
        float xs = __riscv_vfmv_f_s_f32m1_f32(xsum_v) + xs_tail;
        float ys = __riscv_vfmv_f_s_f32m1_f32(ysum_v) + ys_tail;

        float v = xs * xs + ys * ys;
        if (v > ans) ans = v;
    }
    return ans;
}
