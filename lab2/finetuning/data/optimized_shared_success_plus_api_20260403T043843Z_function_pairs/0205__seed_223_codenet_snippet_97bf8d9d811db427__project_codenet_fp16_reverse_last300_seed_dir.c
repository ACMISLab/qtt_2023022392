/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0205
 * Dataset record id: seed_223_codenet_snippet_97bf8d9d811db427
 * sample_id: seed_223_codenet_snippet_97bf8d9d811db427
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
float seed_fn_223_codenet_snip(const _Float16 *restrict xbuf, const _Float16 *restrict ybuf, int n) {
    float ans = 0.0f;
    for (int theta = 0; theta <= 720; theta++) {
        float tx = (float)((theta % 361) - 180) / 180.0f;
        float ty = (float)(((theta * 3) % 361) - 180) / 180.0f;
        float X = 0.0f;
        float Y = 0.0f;
        for (int i = 0; i < n; i++) {
            float px = (float)xbuf[i];
            float py = (float)ybuf[i];
            if (tx * px + ty * py > 0.0f) {
                X += px;
                Y += py;
            }
        }
        float dist2 = X * X + Y * Y;
        if (dist2 > ans) ans = dist2;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_223_codenet_snip(const _Float16 *restrict xbuf, const _Float16 *restrict ybuf, int n) {
    if (n <= 0) return 0.0f;

    const size_t vl = __riscv_vsetvl_e16m4((size_t)n);
    float ans = 0.0f;

    for (int theta = 0; theta <= 720; theta++) {
        const float tx = (float)((theta % 361) - 180) / 180.0f;
        const float ty = (float)(((theta * 3) % 361) - 180) / 180.0f;

        vfloat32m8_t vxacc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        vfloat32m8_t vyacc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        float X_tail = 0.0f;
        float Y_tail = 0.0f;

        int i = 0;
        int vec_end = n - (int)vl;
        for (; i <= vec_end; i += (int)vl) {
            vfloat16m4_t x16 = __riscv_vle16_v_f16m4(xbuf + i, vl);
            vfloat16m4_t y16 = __riscv_vle16_v_f16m4(ybuf + i, vl);
            vfloat32m8_t x = __riscv_vfwcvt_f_f_v_f32m8(x16, vl);
            vfloat32m8_t y = __riscv_vfwcvt_f_f_v_f32m8(y16, vl);

            vfloat32m8_t dot = __riscv_vfmul_vf_f32m8(x, tx, vl);
            dot = __riscv_vfmacc_vf_f32m8(dot, ty, y, vl);
            vbool4_t m_pos = __riscv_vmfgt_vf_f32m8_b4(dot, 0.0f, vl);

            vxacc = __riscv_vfadd_vv_f32m8_m(m_pos, vxacc, x, vl);
            vyacc = __riscv_vfadd_vv_f32m8_m(m_pos, vyacc, y, vl);
        }
        for (; i < n; i++) {
            float px = (float)xbuf[i];
            float py = (float)ybuf[i];
            if (tx * px + ty * py > 0.0f) {
                X_tail += px;
                Y_tail += py;
            }
        }

        (void)__riscv_vsetvl_e32m1(1);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t Xsum_v = __riscv_vfredosum_vs_f32m8_f32m1(vxacc, vzero, vl);
        vfloat32m1_t Ysum_v = __riscv_vfredosum_vs_f32m8_f32m1(vyacc, vzero, vl);
        float X = __riscv_vfmv_f_s_f32m1_f32(Xsum_v) + X_tail;
        float Y = __riscv_vfmv_f_s_f32m1_f32(Ysum_v) + Y_tail;

        float dist2 = X * X + Y * Y;
        if (dist2 > ans) ans = dist2;
    }
    return ans;
}
