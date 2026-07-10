/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0235
 * Dataset record id: seed_253_codenet_snippet_27b0af349022a682
 * sample_id: seed_253_codenet_snippet_27b0af349022a682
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
float seed_fn_253_codenet_snip(const _Float16 *restrict xy, int n, int rounds) {
    float goukei = 0.0f;
    int cnt = 0;
    if (n <= 1 || rounds <= 0) {
        return 0.0f;
    }
    for (int r = 0; r < rounds; ++r) {
        for (int i = 1; i < n; ++i) {
            int i0 = (i - 1 + r) % n;
            int i1 = (i + r) % n;
            float x0 = (float)xy[2 * i0];
            float y0 = (float)xy[2 * i0 + 1];
            float x1 = (float)xy[2 * i1];
            float y1 = (float)xy[2 * i1 + 1];
            float dx = x0 - x1;
            float dy = y0 - y1;
            float d2 = dx * dx + dy * dy;
            float d = (d2 > 0.0f) ? d2 : 0.0f;
            for (int it = 0; it < 4 && d > 0.0f; ++it) {
                d = 0.5f * (d + d2 / d);
            }
            goukei += d;
        }
        cnt += 1;
    }
    return (cnt > 0) ? (goukei / (float)cnt) : 0.0f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_253_codenet_snip(const _Float16 *restrict xy, int n, int rounds) {
    if (n <= 1 || rounds <= 0) {
        return 0.0f;
    }

    const ptrdiff_t stride = (ptrdiff_t)sizeof(_Float16) * 2;
    const int edges = n - 1;
    float sum_scalar = 0.0f;

    size_t vlmax = __riscv_vsetvl_e32m2((size_t)-1);
    vfloat32m2_t vsum = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    int start = 0;
    for (int r = 0; r < rounds; ++r) {
        if (start == 0) {
            int j = 0;
            const int end = edges;
            while (j < end) {
                size_t vl = __riscv_vsetvl_e16m1((size_t)(end - j));

                const _Float16 *base0 = xy + (ptrdiff_t)(2 * j);
                vfloat16m1_t x0h = __riscv_vlse16_v_f16m1(base0, stride, vl);
                vfloat16m1_t y0h = __riscv_vlse16_v_f16m1(base0 + 1, stride, vl);
                vfloat16m1_t x1h = __riscv_vlse16_v_f16m1(base0 + 2, stride, vl);
                vfloat16m1_t y1h = __riscv_vlse16_v_f16m1(base0 + 3, stride, vl);

                vfloat32m2_t x0 = __riscv_vfwcvt_f_f_v_f32m2(x0h, vl);
                vfloat32m2_t y0 = __riscv_vfwcvt_f_f_v_f32m2(y0h, vl);
                vfloat32m2_t x1 = __riscv_vfwcvt_f_f_v_f32m2(x1h, vl);
                vfloat32m2_t y1 = __riscv_vfwcvt_f_f_v_f32m2(y1h, vl);

                vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(x0, x1, vl);
                vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(y0, y1, vl);
                vfloat32m2_t dx2 = __riscv_vfmul_vv_f32m2(dx, dx, vl);
                vfloat32m2_t dy2 = __riscv_vfmul_vv_f32m2(dy, dy, vl);
                vfloat32m2_t d2 = __riscv_vfadd_vv_f32m2(dx2, dy2, vl);

                vbool16_t m_pos = __riscv_vmfgt_vf_f32m2_b16(d2, 0.0f, vl);
                vfloat32m2_t d = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                d = __riscv_vmerge_vvm_f32m2(d, d2, m_pos, vl);

                vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
                for (int it = 0; it < 4; ++it) {
                    vbool16_t m = __riscv_vmfgt_vf_f32m2_b16(d, 0.0f, vl);
                    vfloat32m2_t denom = __riscv_vmerge_vvm_f32m2(one, d, m, vl);
                    vfloat32m2_t t = __riscv_vfdiv_vv_f32m2(d2, denom, vl);
                    vfloat32m2_t s = __riscv_vfadd_vv_f32m2(d, t, vl);
                    vfloat32m2_t d_new = __riscv_vfmul_vf_f32m2(s, 0.5f, vl);
                    d = __riscv_vmerge_vvm_f32m2(d, d_new, m, vl);
                }

                vsum = __riscv_vfadd_vv_f32m2(vsum, d, vl);
                j += (int)vl;
            }
        } else {
            const int len_a = edges - start;
            if (len_a > 0) {
                int j = start;
                const int end = start + len_a;
                while (j < end) {
                    size_t vl = __riscv_vsetvl_e16m1((size_t)(end - j));

                    const _Float16 *base0 = xy + (ptrdiff_t)(2 * j);
                    vfloat16m1_t x0h = __riscv_vlse16_v_f16m1(base0, stride, vl);
                    vfloat16m1_t y0h = __riscv_vlse16_v_f16m1(base0 + 1, stride, vl);
                    vfloat16m1_t x1h = __riscv_vlse16_v_f16m1(base0 + 2, stride, vl);
                    vfloat16m1_t y1h = __riscv_vlse16_v_f16m1(base0 + 3, stride, vl);

                    vfloat32m2_t x0 = __riscv_vfwcvt_f_f_v_f32m2(x0h, vl);
                    vfloat32m2_t y0 = __riscv_vfwcvt_f_f_v_f32m2(y0h, vl);
                    vfloat32m2_t x1 = __riscv_vfwcvt_f_f_v_f32m2(x1h, vl);
                    vfloat32m2_t y1 = __riscv_vfwcvt_f_f_v_f32m2(y1h, vl);

                    vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(x0, x1, vl);
                    vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(y0, y1, vl);
                    vfloat32m2_t dx2 = __riscv_vfmul_vv_f32m2(dx, dx, vl);
                    vfloat32m2_t dy2 = __riscv_vfmul_vv_f32m2(dy, dy, vl);
                    vfloat32m2_t d2 = __riscv_vfadd_vv_f32m2(dx2, dy2, vl);

                    vbool16_t m_pos = __riscv_vmfgt_vf_f32m2_b16(d2, 0.0f, vl);
                    vfloat32m2_t d = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                    d = __riscv_vmerge_vvm_f32m2(d, d2, m_pos, vl);

                    vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
                    for (int it = 0; it < 4; ++it) {
                        vbool16_t m = __riscv_vmfgt_vf_f32m2_b16(d, 0.0f, vl);
                        vfloat32m2_t denom = __riscv_vmerge_vvm_f32m2(one, d, m, vl);
                        vfloat32m2_t t = __riscv_vfdiv_vv_f32m2(d2, denom, vl);
                        vfloat32m2_t s = __riscv_vfadd_vv_f32m2(d, t, vl);
                        vfloat32m2_t d_new = __riscv_vfmul_vf_f32m2(s, 0.5f, vl);
                        d = __riscv_vmerge_vvm_f32m2(d, d_new, m, vl);
                    }

                    vsum = __riscv_vfadd_vv_f32m2(vsum, d, vl);
                    j += (int)vl;
                }
            }

            {
                float x0 = (float)xy[2 * (n - 1)];
                float y0 = (float)xy[2 * (n - 1) + 1];
                float x1 = (float)xy[0];
                float y1 = (float)xy[1];
                float dx = x0 - x1;
                float dy = y0 - y1;
                float d2 = dx * dx + dy * dy;
                float d = (d2 > 0.0f) ? d2 : 0.0f;
                for (int it = 0; it < 4 && d > 0.0f; ++it) {
                    d = 0.5f * (d + d2 / d);
                }
                sum_scalar += d;
            }

            const int len_b = start - 1;
            if (len_b > 0) {
                int j = 0;
                const int end = len_b;
                while (j < end) {
                    size_t vl = __riscv_vsetvl_e16m1((size_t)(end - j));

                    const _Float16 *base0 = xy + (ptrdiff_t)(2 * j);
                    vfloat16m1_t x0h = __riscv_vlse16_v_f16m1(base0, stride, vl);
                    vfloat16m1_t y0h = __riscv_vlse16_v_f16m1(base0 + 1, stride, vl);
                    vfloat16m1_t x1h = __riscv_vlse16_v_f16m1(base0 + 2, stride, vl);
                    vfloat16m1_t y1h = __riscv_vlse16_v_f16m1(base0 + 3, stride, vl);

                    vfloat32m2_t x0 = __riscv_vfwcvt_f_f_v_f32m2(x0h, vl);
                    vfloat32m2_t y0 = __riscv_vfwcvt_f_f_v_f32m2(y0h, vl);
                    vfloat32m2_t x1 = __riscv_vfwcvt_f_f_v_f32m2(x1h, vl);
                    vfloat32m2_t y1 = __riscv_vfwcvt_f_f_v_f32m2(y1h, vl);

                    vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(x0, x1, vl);
                    vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(y0, y1, vl);
                    vfloat32m2_t dx2 = __riscv_vfmul_vv_f32m2(dx, dx, vl);
                    vfloat32m2_t dy2 = __riscv_vfmul_vv_f32m2(dy, dy, vl);
                    vfloat32m2_t d2 = __riscv_vfadd_vv_f32m2(dx2, dy2, vl);

                    vbool16_t m_pos = __riscv_vmfgt_vf_f32m2_b16(d2, 0.0f, vl);
                    vfloat32m2_t d = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                    d = __riscv_vmerge_vvm_f32m2(d, d2, m_pos, vl);

                    vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
                    for (int it = 0; it < 4; ++it) {
                        vbool16_t m = __riscv_vmfgt_vf_f32m2_b16(d, 0.0f, vl);
                        vfloat32m2_t denom = __riscv_vmerge_vvm_f32m2(one, d, m, vl);
                        vfloat32m2_t t = __riscv_vfdiv_vv_f32m2(d2, denom, vl);
                        vfloat32m2_t s = __riscv_vfadd_vv_f32m2(d, t, vl);
                        vfloat32m2_t d_new = __riscv_vfmul_vf_f32m2(s, 0.5f, vl);
                        d = __riscv_vmerge_vvm_f32m2(d, d_new, m, vl);
                    }

                    vsum = __riscv_vfadd_vv_f32m2(vsum, d, vl);
                    j += (int)vl;
                }
            }
        }

        start += 1;
        if (start == n) {
            start = 0;
        }
    }

    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m2_f32m1(vsum, v0, vlmax);
    float sum = __riscv_vfmv_f_s_f32m1_f32(red) + sum_scalar;
    return sum / (float)rounds;
}
